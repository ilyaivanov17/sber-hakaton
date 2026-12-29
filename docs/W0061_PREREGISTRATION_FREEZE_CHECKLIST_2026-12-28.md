# W0061 — preregistration freeze checklist: dependencies and stop conditions

**Дата:** 28.12.2026  
**Статус:** проект контрольного списка; не является разрешением на запуск.  
**База:** W0052, W0055, W0057, W0058, W0059, W0060.  
**Рабочая ветка:** research/w0050-shared-organizer-qa-provenance-20261228  
**HEAD на начало W0061:** f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb

## 1. Назначение

W0061 переводит неизвестные поля из W0060 в упорядоченный контрольный процесс. Для каждого freeze-пункта указаны обязательный результат/артефакт, зависимости, критерий PASS, условие STOP и связь с W0036 gates / блокерами R1–R4.

Документ задаёт, что должно быть готово до запуска, но не заполняет неизвестные значения за организаторов, не создаёт манифесты реальных данных и не снимает W0036 hold.

Владелец подтвердил, что дополнительных ответов организаторов сейчас нет. Повторно запрашивать уже полученные ответы или запись встречи не требуется. Если необходимого официального факта нет в имеющихся материалах, он остаётся OPEN; нельзя заменять его догадкой.

## 2. Главные правила freeze

1. **Никакого исполнения при активном W0036.** Документальный PASS по одному пункту не даёт разрешения читать данные, строить cache, обучать, считать Source OOF, запускать inference, открывать Target или измерять compute.
2. **Сначала фиксируются протокол и идентичность, затем результаты.** Cohort, folds, seeds, masks, preprocessing, scoring, uncertainty, thresholds, failure policy и compute cap должны быть заморожены до просмотра соответствующих outcomes.
3. **Candidate/control сравниваются на одном и том же основании.** Идентичные raw observations, cohort IDs, timestamp masks, folds, directions, seeds, class order и правила исключений.
4. **Pack-local ontology сохраняется.** Analyte_i не объединяется между Packs без официального crosswalk.
5. **Strict zero-shot не смешивается с adaptation/calibration.** Любые разрешённые режимы описываются отдельными протоколами, без переноса их статистик в zero-shot.
6. **Fail closed.** Недостающий hash, неразрешённая неоднозначность, неполное Q40 покрытие, несовпадение cohort или provenance — STOP, а не предупреждение с продолжением.
7. **Никакой подстройки после результатов.** Нельзя менять folds, cohort, thresholds, class order, правила исключения или оценочную процедуру после просмотра метрик.

## 3. Зависимости и порядок работ

Последовательность:

**Authority/hold release → identity + cohort + data contract → Q40 truth/review → folds and masks → pipeline parity → scoring/training/statistics/thresholds → compute budget → frozen preregistration → authorized Source run → Source GO/NO-GO → independent Target authorization → one-shot Target evaluation → submission.**

Эта цепочка не означает, что все пункты можно выполнять прямо сейчас. До явного разрешения W0036 разрешена только документационная подготовка и статический review.

| ID | Freeze block | Depends on | Gate / blocker |
|---|---|---|---|
| F00 | Явное разрешение на конкретный этап и границы доступа | Организационное/проектное решение | W0036 |
| F01 | Физическая идентичность сенсоров и Pack-local ontology | F00 для data-backed verification; официальные карты | R2 |
| F02 | Cohort manifest и provenance | F01, правила официального core | H3, R1 |
| F03 | Data contract и политика исключений | F01, W0051 evidence separation | R4 |
| F04 | Q40 event truth, dual review, adjudication | F01–F03, H1 governance | H1 |
| F05 | Grouping, outer/inner folds, direction manifest | F01–F04, F02 cohort freeze | H3 |
| F06 | Candidate/control raw pipeline parity | F03–F05, W0055/W0057 implementation contract | H3 |
| F07 | Scoring and information regime | Официальное scoring specification | R1, H2 |
| F08 | Training, validation, seeds, model-selection policy | F05–F07 | H3 |
| F09 | Metrics, uncertainty, GO/NO-GO thresholds | F05, F07, F08 | H3 |
| F10 | Measured compute cap and hardware profile | F06, approved bounded pilot or valid prior measurement | H4 |
| F11 | Machine-readable preregistration + provenance freeze | F01–F10 | H3 |
| F12 | Source execution authorization and Source OOF | F00–F11; all applicable W0036 gates explicitly passed | W0036 |
| F13 | Independent Target authorization and one-shot evaluation | Source GO, official Target cohort/interface, frozen checkpoints | H2 |
| F14 | Submission/reproducibility release | Frozen final artifact and official submission contract | P6 |

## 4. Freeze checklist

### F00 — authorization boundary and W0036 release

- [ ] **F00.1** Получено явное решение, какие конкретно действия разрешены: документация, ограниченный pilot, Source-only preprocessing, Source OOF, Target evaluation.
- [ ] **F00.2** Указаны допустимые источники/каталоги, Pack scope, cohort scope, исполнители и временные границы разрешения.
- [ ] **F00.3** Зафиксированы запрещённые операции и условия немедленной остановки.
- [ ] **F00.4** В W0036 указано, какие gates пройдены, какими доказательствами и кем принято решение.

**PASS:** есть однозначная запись об авторизации именно того этапа, который планируется выполнять.  
**STOP:** есть только предположение, устное пожелание или разрешение на другой этап. Нельзя считать разрешение на документацию разрешением на данные/эксперимент.  
**Текущий статус:** BLOCKED. W0036 остаётся активным.

### F01 — sensor identity, Pack identity and ontology

- [ ] **F01.1** Для каждого Pack есть авторитетная таблица experiment_id → physical sensor/chip → A/B alias → p1/p2/p3, если эти alias применяются.
- [ ] **F01.2** Установлено, что обозначают A и B в каждом конкретном Pack; не выводить физическую идентичность из букв.
- [ ] **F01.3** Сохранён Pack-local class_order из семи классов для каждого Pack.
- [ ] **F01.4** Cross-Pack chemical crosswalk приложен только если он действительно предоставлен и авторизован; иначе pooling запрещён.
- [ ] **F01.5** Парные measurement IDs и repeated-measurement relationships описаны однозначно.

**PASS:** все identity keys однозначны, с источником и версией; candidate/control используют одну карту.  
**STOP:** alias неоднозначен, физический чип неизвестен, labels смешаны между Packs или связь пар не доказана.  
**Текущий статус:** OPEN — R2.

### F02 — cohort and sample manifest

- [ ] **F02.1** Сформирован полный ID-level manifest с Pack, measurement ID, pair/group ID, physical sensor, label, date/group и разрешённым cohort role.
- [ ] **F02.2** Для каждого файла в разрешённом manifest предусмотрены canonical path и SHA-256; пути не выходят за разрешённый root.
- [ ] **F02.3** Manifest различает Source TRAIN, Source outer TEST/OOF, diagnostic-only и, если отдельно разрешено, Target.
- [ ] **F02.4** Cohort manifest и его schema version имеют hash; нет неописанных добавлений/удалений.
- [ ] **F02.5** Pack_3 local 1,025 paired IDs либо остаются все 1,025 для локального Source comparison, либо любое иное решение обосновано авторитетным ID-level источником.
- [ ] **F02.6** Локальная 1,025 cohort не называется официальным core из 1,024 без официального подтверждения.

**PASS:** одна версия ID-level cohort используется кандидатом и control; спорные ID явно разрешены или явно маркированы как local-only.  
**STOP:** cohort определяется постфактум, ID выпадают без audit trail, hash не совпадает или local cohort выдается за official core.  
**Текущий статус:** NOT FROZEN — H3/R1. Сам факт локального списка не означает разрешение его читать или исполнять.

### F03 — raw data contract and exclusions

- [ ] **F03.1** Duplicate Timestamp: отдельно определены точные дубли и конфликтующие дубли с разными значениями; зафиксирован детерминированный способ обработки и журнал исключённых строк.
- [ ] **F03.2** ADC sentinel 10,400,000 Ω обрабатывается как invalid/missing, а не как физическое измерение; зафиксированы маска и правила распространения missingness.
- [ ] **F03.3** Общая температурная поддержка A/B определена до построения сравнительных признаков; запрещена экстраполяция за общую область.
- [ ] **F03.4** Зафиксированы grid step, interpolation, anti-aliasing и порядок ресэмплинга, если ресэмплинг требуется.
- [ ] **F03.5** BME688/humidity/environment поля optional; задан fallback при отсутствующих, нулевых и ненадёжных значениях.
- [ ] **F03.6** Purge, analyte response и post-air recovery остаются разными семантическими фазами; объединение требует отдельного обоснования.
- [ ] **F03.7** Service/gas replacement/unstable/ambiguous intervals не включаются в informative phase; исключение файла требует объективной причины и provenance.
- [ ] **F03.8** Не применяется неподтверждённая time-based drift correction.
- [ ] **F03.9** Candidate и control получают одни и те же исходные наблюдения и правила data cleaning.

**PASS:** правила детерминированы, версионированы, имеют тестируемые примеры и одинаково применяются к обеим веткам сравнения.  
**STOP:** конфликтующий duplicate разрешается случайно, sentinel попадает как число, делается extrapolation, либо файл исключается на основании результата модели.  
**Текущий статус:** OPEN — R4; часть ограничений известна, но полная политика не заморожена.

### F04 — Q40 event truth and review governance

- [ ] **F04.1** Для каждого raw file annotation package привязан к SHA-256, Pack, physical sensor, measurement ID и semantic phase.
- [ ] **F04.2** Есть timestamp-bounded positive informative V-sweep intervals и negative gas-replacement/service-hold/short-transition/unstable/ambiguous intervals.
- [ ] **F04.3** Покрыты все четыре Pack и обе физические стороны сенсоров.
- [ ] **F04.4** Обычные monotonic crossings около 300 °C не отбрасываются автоматически.
- [ ] **F04.5** Два независимых reviewer review полны (reviewed=true, complete=true), имеют различимые reviewer identities и покрывают все требуемые фазы.
- [ ] **F04.6** Reviewer authority подтверждена вне одной только строки reviewer ID.
- [ ] **F04.7** Disagreement spans учтены; adjudication имеет resolved decision, отдельного adjudicator и привязку к окончательной reviewed/complete annotation.
- [ ] **F04.8** Для всех трёх фаз есть полное coverage, нет неразрешённых overlaps/gaps; canonical annotation, review, adjudication и combined mask hashes зафиксированы.
- [ ] **F04.9** Есть cross-Pack и both-sensor audit; структурная валидность JSON не выдаётся за физическую достоверность event labels.

**PASS:** реальная Q40 truth package прошла независимый governance/coverage audit, а aggregate attestation проверяется fail-closed.  
**STOP:** нет реальной аннотации, reviewer authority, adjudication, coverage или hash binding. Синтетические тесты и температурная эвристика не заменяют этот gate.  
**Текущий статус:** BLOCKED — H1.

### F05 — grouping, folds and direction manifest

- [ ] **F05.1** Синхронные A/B counterparts и повторные измерения одного независимого объекта остаются в одной outer group.
- [ ] **F05.2** Outer TEST date/group полностью исключён из fit, normalization, feature selection, early stopping и model selection данного fold.
- [ ] **F05.3** EXP-025 template (P1=3, P2=2, P3=4, P4=3) используется только после проверки совместимости с финальной Q40 cohort; иначе строится новый split manifest до результатов.
- [ ] **F05.4** Для каждого fold зафиксированы train IDs, held-out IDs, group IDs, date boundaries и manifest hash.
- [ ] **F05.5** A→B и B→A — отдельные задачи; физические стороны подтверждены F01.
- [ ] **F05.6** Все 3 seed values записаны буквально; число fit и порядок запуска вычислены из frozen manifest.
- [ ] **F05.7** Внутренний validation policy заранее разрешает ситуацию, когда в inner split нет всех семи классов: либо fixed-epoch policy, либо отдельный валидированный Source-only contract. Нельзя постфактум выбирать вариант по score.
- [ ] **F05.8** Same-sensor A→A/B→B остаётся diagnostic-only и не подменяет cross-sensor score.

**PASS:** split manifest однозначен, hash-locked и не допускает group leakage; направления и seeds фиксированы.  
**STOP:** пара/повтор пересекает TRAIN/TEST, физический A/B неизвестен, fold зависит от исходов или class support не соответствует заранее объявленному правилу.  
**Текущий статус:** PARTIAL DESIGN / NOT FROZEN — H3, R2.

### F06 — candidate/control implementation and parity

- [ ] **F06.1** Candidate frozen as existing W0047 architecture/config; любые изменения получают новый revision ID и отдельный review.
- [ ] **F06.2** Control — неизменённый PT-005 compensated-feature path, заново построенный из тех же raw observations и Q40 masks.
- [ ] **F06.3** PT-005 cached feature tensors не инвертируются и не используются как суррогат фазовых raw views.
- [ ] **F06.4** Реализован typed Q40-validated sample/eligibility token, связанный с file hash, exact timestamp mask, Pack/sensor/measurement, policy, reviews и adjudication hashes.
- [ ] **F06.5** Builder ограничен locked SourcePlan/manifest allowlist, проверяет canonical path, SHA-256 и sample identity.
- [ ] **F06.6** Checkpoint schema связывает Source cohort/manifest, train IDs, outer fold, direction, builder/code/config, Q40 provenance и preregistration hash.
- [ ] **F06.7** Source-only normalizer fit только на Source TRAIN; checkpoint сохраняет точную provenance статистик.
- [ ] **F06.8** Target inference — отдельная Path T; один файл на вызов; никакого Target fitting, batch stats, calibration или paired Target counterpart в strict zero-shot.
- [ ] **F06.9** Все ошибки identity/hash/Q40/fold/direction/class-order/provenance приводят к fail-closed отказу.

**PASS:** candidate и control воспроизводимы, provenance-complete и сопоставимы; текущий W0047 raw builder с Q40_UNVERIFIED не считается готовым.  
**STOP:** plain tensor обходят Q40 attestation, arbitrary path допускается, control использует иной cohort/mask или Target влияет на Source fit.  
**Текущий статус:** DESIGN ONLY — H1/H3. W0055/W0057 являются контрактом, а не выполненной интеграцией.

### F07 — official scoring and information regime

- [ ] **F07.1** Зафиксировано, какой именно режим оценивается: strict zero-shot, unlabeled adaptation и/или few-shot calibration.
- [ ] **F07.2** Для каждого режима перечислено, какие Target observations, labels, paired counterparts и statistics разрешены.
- [ ] **F07.3** Получена однозначная BA1/BA2 формула и правило агрегации по Pack/class/direction.
- [ ] **F07.4** Зафиксированы calibration count, ID selection, порядок выбора, disjointness от scored cohort и исключение calibration examples из score.
- [ ] **F07.5** До получения официальной формулы внутренний Source OOF BACC обозначается только как исследовательская метрика, не BA1/BA2.
- [ ] **F07.6** Extra Pack/13-class data не используется для tuning или cross-Pack pooling без явного разрешения.

**PASS:** официальный scoring/information specification однозначен, а каждый экспериментальный режим изолирован.  
**STOP:** BA1/BA2 вычисляется по догадке, calibration leakage возможен или strict zero-shot использует Target-side fitting.  
**Текущий статус:** OPEN — R1; Target regime дополнительно связан с H2.

### F08 — training and model-selection protocol

- [ ] **F08.1** Candidate architecture/config, optimizer, loss, batch policy, epochs/updates and deterministic settings зафиксированы.
- [ ] **F08.2** Все trainable parameters и normalizer statistics получают данные только из Source TRAIN соответствующего fold.
- [ ] **F08.3** Early stopping/validation/fixed-epoch policy определена до запуска; нет выбора по outer TEST.
- [ ] **F08.4** Candidate и control имеют одинаковую policy для data access, folds, seeds и stopping; различия явно перечислены как свойство модели.
- [ ] **F08.5** Нет architecture/hyperparameter/feature-selection sweep; W0052 сравнивает один существующий W0047 candidate с одним matched PT-005 control.
- [ ] **F08.6** Любой failure (missing class support, non-finite, provenance mismatch, budget exceedance) имеет предопределённый outcome, без молчаливого retry на изменённых условиях.

**PASS:** training policy полностью воспроизводима и не использует held-out outcomes для настройки.  
**STOP:** epochs/selection меняются после просмотра метрик, Target statistics участвуют в fit или candidate/control получают разные selection privileges.  
**Текущий статус:** PARTIAL DESIGN — H3.

### F09 — metrics, uncertainty and decision thresholds

- [ ] **F09.1** Primary internal metric определена как seven-class macro BACC по Pack × direction × outer date fold с явным Pack-specific class order.
- [ ] **F09.2** Все 8 Pack × direction contexts публикуются отдельно; aggregate не скрывает провал Pack/class.
- [ ] **F09.3** Отчёт включает per-class support/recall, air recall, confusion matrix, paired candidate-control fold differences и provenance.
- [ ] **F09.4** Зафиксирован uncertainty estimator, единица ресэмплинга и ограничения малых чисел date folds; temperature-grid points, rows и seeds не считаются независимыми samples.
- [ ] **F09.5** Черновой GO rule (+0.03 equal-weight mean BACC, улучшение минимум в 6/8 contexts, не хуже −0.03 ни в одном context, отсутствие нового zero-recall collapse) подтверждён как внутреннее исследовательское правило до результатов либо заменён до результатов с документированным обоснованием.
- [ ] **F09.6** Численный air-recall non-inferiority/degradation limit и уровень его применения (context/aggregate) явно определены. W0045 strategy review содержит прежний draft-порог: air recall не должен снижаться более чем на 0.03 в любом Pack×direction context. W0052 оставляет качественное “does not materially degrade”, а W0058/W0060 называют численный предел unresolved; 0.03 — не утверждённый и не frozen threshold.
- [ ] **F09.7** NO-GO правила и правило прекращения кандидата заморожены; после результата нельзя ослабить порог.
- [ ] **F09.8** Внутренние GO thresholds не маркируются как официальный contest pass threshold.

**PASS:** метрики, uncertainty и все decision thresholds определены до запуска и имеют машинно-проверяемую реализацию/спецификацию.  
**STOP:** отсутствует air-recall numeric limit, uncertainty выбрана после outcomes, или агрегат скрывает провал контекста.  
**Текущий статус:** PARTIAL — H3. W0052 threshold values are draft research criteria, not organizer criteria.

### F10 — measured compute budget

- [ ] **F10.1** Указан аппаратный профиль и ограничения среды выполнения.
- [ ] **F10.2** Получено отдельное явное разрешение на ограниченный deterministic pilot, если он необходим для измерения; разрешение задаёт scope, dataset subset, worker count, runtime cap and allowed metrics.
- [ ] **F10.3** Builder time, fit time per fold/seed, peak RAM, checkpoint size, updates/epochs и total wall-clock измерены на разрешённом scope.
- [ ] **F10.4** Per-fit compute cap и stop-on-budget-exceed rule заморожены одинаково для candidate/control.
- [ ] **F10.5** Исторические PT-005 runtimes и W0045 2.896× input-width ratio не выдаются за измеренный runtime W0047.

**PASS:** compute cap основан на реальном разрешённом измерении или на валидном заранее существующем measurement, применимом к текущему pipeline.  
**STOP:** pilot выполняется под активным hold, hardware profile не указан, либо compute fairness выводится только из равных epochs.  
**Текущий статус:** BLOCKED — H4.

**Особая зависимость / возможный governance deadlock:** W0036 запрещает compute pilot, но H4 требует измерений. Этот checklist не разрешает противоречие самостоятельно. Для продвижения нужен отдельный разрешённый bounded pilot либо уже существующие релевантные измерения с доказанной применимостью. До этого H4 остаётся BLOCKED; нельзя самовольно проводить pilot «ради закрытия H4».

### F11 — machine-readable preregistration freeze

- [ ] **F11.1** Один versioned manifest включает cohort/fold/group IDs, raw hashes, Q40 policy/annotation/adjudication/mask hashes, class order, directions, seeds, builder/config/checkpoint versions.
- [ ] **F11.2** Manifest включает scoring/information regime, metric definitions, uncertainty estimator, GO/NO-GO thresholds, air-recall limit, training/stopping policy, compute cap и failure handling.
- [ ] **F11.3** Candidate/control parity подтверждена manifest comparison.
- [ ] **F11.4** Manifest, source code revision and config are hashed; freeze timestamp and approving owner are recorded.
- [ ] **F11.5** Любое изменение после freeze создаёт новую версию до execution; результаты старой версии не смешиваются с новой.

**PASS:** preregistration полностью заполнена, review одобрен, все ссылки/hashes разрешаются и manifest immutable.  
**STOP:** любое обязательное поле UNKNOWN/TBD, hash mismatch или незадокументированное изменение.  
**Текущий статус:** NOT READY — H3.

### F12 — Source execution and OOF authorization

- [ ] **F12.1** F00–F11 имеют PASS там, где они применимы к Source OOF.
- [ ] **F12.2** W0036 gate owner explicitly records H1/H3/H4 disposition and confirms whether H2 is required for this exact Source-only stage; no team member infers gate waiver.
- [ ] **F12.3** Source data access scope and one-run protocol are explicitly authorized.
- [ ] **F12.4** First execution follows frozen manifest exactly; no exploratory run on the evaluation folds.
- [ ] **F12.5** Any contract/provenance/leakage/compute violation stops the run and invalidates affected outputs.

**PASS:** explicit stage-specific authorization and frozen protocol are both present.  
**STOP:** W0036 remains active, gate applicability is ambiguous, or any required prior block is not PASS.  
**Текущий статус:** BLOCKED. No Source OOF or real-data execution authorized.

### F13 — independent Target evaluation

- [ ] **F13.1** Source candidate passes the frozen Source GO rule.
- [ ] **F13.2** Organizers authorize exact independent Target cohort, access/interface, information regime and permitted outputs.
- [ ] **F13.3** Target cohort is independent of all model-selection/threshold development and is not the reused local holdout.
- [ ] **F13.4** Candidate and control checkpoints are frozen and hashed before Target cohort is opened.
- [ ] **F13.5** One-shot procedure, operator, input order, per-file independence and audit log are fixed.
- [ ] **F13.6** No Target adaptation/calibration/batch stats occur in strict zero-shot; any separately allowed mode has its own preregistration.
- [ ] **F13.7** Final report separates official BA1/BA2 from internal Source OOF metrics and reports Pack/direction/class support.

**PASS:** independent authorized cohort and one-shot procedure are demonstrably independent and fully audited.  
**STOP:** local reused holdout, repeated evaluation-driven tuning, unclear information regime, or checkpoint opened after Target access.  
**Текущий статус:** BLOCKED — H2/R1.

### F14 — final submission and reproducibility

- [ ] **F14.1** Public repository contains only intended deliverables and no prohibited/private raw data.
- [ ] **F14.2** Pinned requirements and clean-environment installation/smoke test are recorded.
- [ ] **F14.3** Weights/checkpoints have provenance and load in the documented inference interface.
- [ ] **F14.4** Подготовлена презентация в PDF на 1–3 слайда с архитектурой, логикой, результатами и ограничениями; если в комплект включены notebook/demo, проверены их исполняемость и фактический интерфейс.
- [ ] **F14.5** Final README explains setup, per-file inference, class order, Pack identity, supported modes, limitations and reproducibility.
- [ ] **F14.6** Final artifact manifest and checksums are recorded.
- [ ] **F14.7** Сформирован ZIP или TAR.GZ с кодом, ноутбуками/скриптами, зависимостями и конфигурациями.
- [ ] **F14.8** Подготовлен Markdown-отчёт с BA, precision, recall, confusion matrices, описанием sample/split и параметров.
- [ ] **F14.9** Составлен перечень сторонних библиотек/моделей и их лицензий.

**PASS:** clean-environment reproducibility and submission-contract review pass.  
**STOP:** missing weights/dependencies/interface, unverifiable checkpoint provenance or private data in public repository.  
**Текущий статус:** NOT DONE — P6.

## 5. Compact STOP matrix

| STOP trigger | Immediate action | What remains invalid |
|---|---|---|
| W0036 hold active or authorization unclear | Do not access data/run any stage | All real-data execution |
| Physical A/B or class identity unresolved | Stop cohort/fold construction | Pair mapping, transfer evaluation |
| Cohort/hash mismatch | Quarantine manifest/run; no silent repair | Candidate/control comparison |
| Q40 annotation/review/adjudication incomplete | Reject affected sample/whole gate as defined by frozen policy | Eligibility and all dependent metrics |
| Duplicate Timestamp conflict unresolved | Do not choose row heuristically | Affected file/sample |
| Extrapolation or inconsistent temperature support | Stop feature build | Candidate/control parity |
| Group leakage or held-out date influences fit | Invalidate affected fold/run | Source OOF |
| Candidate/control masks/cohort differ | Invalidate paired comparison | GO decision |
| Target statistics enter strict zero-shot | Mark protocol violation; no zero-shot claim | Strict zero-shot score |
| Missing class support contrary to frozen policy | Stop fold; do not improvise validation | Fold and aggregate |
| Threshold/metric changed after outcomes | Invalidate decision claim; new prereg version before new authorized run | GO/NO-GO claim |
| Compute cap exceeded | Stop immediately; preserve logs | Run under frozen budget |
| Checkpoint/hash/provenance mismatch | Reject checkpoint | Inference/score |
| Target cohort opened before checkpoint freeze | Stop; cohort no longer qualifies as untouched | Independent Target evaluation |

## 6. Current readiness snapshot

| Area | State | Reason |
|---|---|---|
| W0036 authority | BLOCKED | Hold active; no stage-specific release |
| F01 identity/ontology | OPEN | Physical A/B/p1-p2-p3 and chemical crosswalk unresolved |
| F02 cohort | NOT FROZEN | Local Pack_3 1,025 vs official 1,024 distinction; no final hashed manifest |
| F03 data contract | OPEN | Conflicting duplicates and exact common temperature/resampling policy unresolved |
| F04 Q40 | BLOCKED | Real event truth, independent review, adjudication and coverage not established |
| F05 folds/seeds | PARTIAL | Design exists; exact cohort, fold IDs and seed values not frozen |
| F06 pipeline parity | DESIGN ONLY | W0055/W0057 contracts exist; production-ready typed integration not completed |
| F07 scoring/regime | OPEN | BA1/BA2 and information regime unresolved |
| F08 training policy | PARTIAL | Model concept fixed; full validation/stopping manifest absent |
| F09 metrics/uncertainty | PARTIAL | Draft thresholds exist; uncertainty and air-recall numeric limit absent |
| F10 compute | BLOCKED | Pilot prohibited; measured cap absent |
| F11 preregistration | NOT READY | Multiple required fields remain unknown |
| F12 Source OOF | BLOCKED | No authorization and upstream gates incomplete |
| F13 Target | BLOCKED | No independent authorized cohort/interface |
| F14 submission | NOT DONE | Final package not audited |

## 7. Relationship to W0060 and evidence provenance

- W0060 remains the inventory of confirmed written facts, W0051 oral/ASR clarifications, internal research proposals and unknowns.
- W0061 adds order, dependencies, PASS/STOP criteria and execution boundaries; it does not upgrade evidence status.
- W0051 remains oral/ASR-only, not a formal rule amendment.
- W0052 GO thresholds remain internal research criteria, not organizer pass criteria.
- W0045 strategy review previously proposed an air-recall loss limit ≤0.03 in any Pack×direction context. W0052 later retained only a qualitative “does not materially degrade” condition, and W0058/W0060 mark the numeric guardrail unresolved. Treat 0.03 as a prior project draft—not an approved/frozen threshold—and resolve the numeric criterion before preregistration freeze.
- EXP-025 fold counts are a historical template, not a frozen current fold manifest.
- Pack_3 local 1,025 paired IDs are not asserted to be the official 1,024-pair core.
- No new organizer questions are issued by this iteration.

## 8. W0036 gate disposition after W0061

- **H1 Q40: BLOCKED.** F04 requires real timestamp-bounded annotations, independent authorized review, resolved adjudication and full cross-Pack/both-sensor coverage.
- **H2 independent Target: BLOCKED.** F07/F13 require official scoring/information regime and an authorized independent Target cohort/interface.
- **H3 preregistration: PARTIAL.** F01–F09/F11 list all fields, but identity, cohort, data contract, folds/seeds, uncertainty, air-recall limit and complete failure policy are not frozen.
- **H4 compute: BLOCKED.** F10 needs approved bounded measurement or applicable existing evidence; current hold prohibits pilot.
- **R1 scoring: OPEN.** Official BA1/BA2, calibration selection/exclusion and information regime unresolved.
- **R2 ontology/hardware: OPEN.** Physical sensor mapping and cross-Pack chemical crosswalk unresolved.
- **R3 W0051 provenance: CONSERVATIVE.** Oral-only; no recording chase.
- **R4 data contract: OPEN.** Duplicate conflicts, common temperature grid and exact exclusion policy unresolved.

## 9. What W0061 did and did not do

**Done**
- Converted W0060 unknowns into 15 ordered freeze blocks with dependencies.
- Added PASS and STOP criteria to every block.
- Separated authorization, Source OOF and independent Target evaluation.
- Identified the H4 authorization/measurement dependency deadlock.
- Added a compact STOP matrix and current readiness snapshot.

**Not done**
- No code, config, schemas, tests or runtime behavior changed.
- No raw Source/Target data, cache, labels, annotations, predictions or checkpoints accessed.
- No preprocessing, Source OOF, training, inference, calibration, Target evaluation, BACC, compute pilot or experiment run.
- No W0036 gate passed or hold lifted.
- No new organizer request sent.
- No Git staging, commit, push, PR or merge.

**Next single task:** W0062 — static audit of the freeze checklist against the repository's existing project instructions and submission requirements; resolve wording/ownership conflicts only from already available documentation, without opening data or running tests.
