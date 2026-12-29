# W0096 — official scoring implementation audit (29.12.2026)

**Status:** read-only code/documentation audit completed. No scripts, experiments, tests, training, inference, calibration, preprocessing, cache build, or Target operation were run. No historical metrics or code were changed.

## 1. Краткий вывод

1. **Официальная верхнеуровневая формула подтверждена документом задания:** T = 100 × (BA1 + BA2); BA1 описана как Balanced Accuracy исходного сенсора, BA2 — другого сенсора. Это единственная подтверждённая часть формулы итогового technical score.
2. **В репозитории нет реализации официального scorer, который вычисляет BA1, BA2 и T по окончательному competition protocol.** Найдены внутренние функции Balanced Accuracy и несколько несовпадающих способов aggregation для Source CV / OOF.
3. Каноническая Torch-реализация считает Balanced Accuracy как арифметическое среднее recall по семи индексам; canonical class order — Pack-local air, Analyte_1…Analyte_6. Основной paired-transfer API требует наличия всех семи true classes.
4. Реальные research pipelines не используют одну общую aggregation formula: встречаются pooled OOF predictions, среднее run/fold metrics, среднее контекстов Pack×direction и отдельный equal_pack_* summary. Эти числа остаются **INTERNAL / SOURCE / RESEARCH-ONLY**, а не официальными BA1/BA2.
5. A→B и B→A обычно считаются отдельно. В некоторых aggregate helpers они затем смешиваются в общий context mean; ни один найденный helper не доказывает, что это официально установленный порядок формирования BA1/BA2.
6. **Q112 primary source в рассмотренных файлах не найден.** W0095 содержит лишь пересказ “substance of Q112” из прежнего handoff и само называет его provisional clue. Адресат и scope ответа UNKNOWN. Его нельзя считать подтверждением равного Pack weighting для BA1 и BA2.
7. **R1 = PARTIAL.** Формула T и смысл BA1/BA2 подтверждены; точная Pack/direction/mode aggregation и первоисточник Q112 остаются OPEN.

## 2. Основание: что именно установлено официальными материалами

В текстовой копии официального конкурсного задания docs/official/Challenge_final_Задание.txt, раздел 04 «Оценка и ограничения» (страница 4), указано:
- Balanced accuracy на данных исходного сенсора — BA₁, на данных другого сенсора — BA₂;
- каждая величина находится в диапазоне 0–1;
- техническая шкала — 0.01 BA за один технический балл;
- T = 100 × (BA₁ + BA₂), максимум 200 technical points;
- precision, recall и confusion matrices необходимо представить дополнительно;
- единый порядок split, использования второго сенсора, направлений переноса и агрегации по экспериментам должен быть доведён организаторами отдельно.

Тот же документ прямо говорит, что порядок агрегации по экспериментам должен быть сообщён отдельно. W0095 поэтому корректно оставляет этот вопрос открытым: само наличие T formula не определяет, как из Pack/direction metrics получить BA1 и BA2.

W0095 Section 2.1 confirms the formula and WASS absence; Section 3 explicitly lists unresolved Pack and direction weights; Section 4 defines the internal Pack×direction reporting matrix. W0094 Section 5 records the same R1 status as PARTIALLY CONFIRMED / OPEN. Active organizer Q&A does not contain a confirmed answer that settles these remaining fields.

## 3. Таблица найденных scoring-функций и reporting implementations

| File / function | Location | Что вычисляет | Как использует классы / агрегирует | Статус относительно official score |
|---|---|---|---|---|
| src/torch_native/metrics.py — build_confusion_matrix, compute_classification_metrics | 22–53, 56–99 | Confusion matrix, per-class recall/precision, macro metrics; BA = mean recall | Fixed class_count; true-class support guard optional in confusion helper and enabled by default in classification helper | Canonical internal metric primitive; не вычисляет BA1/BA2/T |
| src/torch_native/contracts.py — CLASS_NAMES, CLASS_COUNT, pack_class_order, encode_labels | 10–11, 263–286 | Canonical seven-class mapping | Pack-prefixed labels; order air, Analyte_1…6; exactly one Pack per class order | Supports Pack-local ontology; не задаёт official Pack weighting |
| src/torch_native/paired_transfer.py — paired result scorer | 500–514 | Converts source paired labels and predicted indices to canonical classification metrics | Uses CLASS_COUNT; calls compute_classification_metrics(... require_all_true_classes=True) | Per-Pack/per-evaluation-plan metric only; no official BA1/BA2/T aggregation |
| scripts/run_7class_transfer_eval.py — _class_order, _metrics_record, transfer/source-CV aggregation | 140–160, 286+, 600–620, 711–723, 755–756, 809–828, 916–926 | Per-run transfer BACC and Source date-blocked CV BACC | Pack-local class order; both directions are separate transfer rows; summaries group Pack×direction×variant×model or Pack×sensor×model | Explicitly reports every Pack/direction separately; source CV and paired transfer summaries are research outputs, not BA1/BA2/T |
| scripts/run_exp025_pt005_pack_local_source_cv.py — metric_payload, aggregate_results | 185–205 (metric helper), 389–498 (aggregate) | Pack-local Source OOF BACC after date-held-out folds | Predictions are concatenated over the Pack’s OOF dates per Pack×train sensor×eval sensor×seed; BACC is computed once on the combined OOF rows. Cross and same-sensor aggregate rows are averaged separately; cross_by_pack averages rows within each Pack | Explicit Source-domain research metric; internal equal weighting over Pack×direction×seed rows is not official BA2 |
| scripts/run_exp026_pack_local_same_sensor_control.py — run scorer and context summary | 665–711, 749–790 | Seven-class same-sensor control BACC by run; context means | Builds confusion matrix with fixed Pack class order; computes recall for all seven indices; flags runs missing true classes; aggregates valid rows by Pack×configured direction, then equal-means 8 Pack×direction contexts when complete | Internal same-sensor ceiling/control; not official BA1 |
| scripts/run_m24_packlocal_m22_source_cv.py — metric_payload and summary | 154–170, 518–548, 578–597 | BACC on each outer date×direction×seed fold for one Pack | Canonical helper with all-seven-class guard; mean across outer runs per variant; A→B and B→A means also shown separately | One-Pack Source OOF model-selection evidence; metadata says competition_eligible=False; no Pack aggregation |
| scripts/team6_m40_ensembles.py — summarize, equal_pack_strict, equal_pack_nonstrict | 55–73, 101–121, 139–151 | Fold-mean, pooled and direction-level BACC for selected ensembles | Per Pack: per-fold BACC is averaged over (direction,date); pooled BACC is computed after concatenating rows; direction means separate; final equal-Pack mean averages one selected Pack-level fold mean across four Packs | Internal Source-only strict/non-strict summary; direction aggregation is implicit in the per-Pack fold mean; not official score |
| scripts/analyze_7class_transfer_failures.py — _metric_from_counts | 55–74 | Custom BACC / macro recall | Fixed CLASS_COUNT recall vector; absent true-class support is set to recall 0 and remains in macro denominator | Post-hoc diagnostic; not official scorer |
| Legacy sklearn runners (e.g. scripts/mox_train_baseline.py, scripts/mox_exp011_model_development.py) | 160, 220 respectively | Per-run BACC | sklearn.metrics.balanced_accuracy_score; effective classes are determined from labels present in that evaluation subset | Historical experiment metrics; no BA1/BA2/T aggregation |

*Line references above are source line numbers in the reviewed working tree, not statements that the corresponding code was executed in W0096.*

## 4. Реальный порядок вычисления Balanced Accuracy

### 4.1 Canonical Torch path

The canonical implementation in src/torch_native/metrics.py is:

1. Build a confusion matrix with rows = true class and columns = predicted class (build_confusion_matrix, lines 22–53).
2. For each of the seven class indices, calculate recall as diagonal count / true-class support (compute_classification_metrics, lines 56–99).
3. Calculate Balanced Accuracy as the arithmetic mean of those seven recall values. This is macro recall, **not** accuracy weighted by sample count and not a weighted mean of class recalls.
4. Compute macro precision separately. Precision is not part of BA.
5. With require_all_true_classes=True, missing true-class support is rejected. With the guard disabled, the canonical helper records zero recall for an unsupported true class.

The fixed canonical names are air, Analyte_1, …, Analyte_6 (contracts.py:10–11). pack_class_order(pack) prefixes each name with that Pack and returns the fixed order (contracts.py:263–268). encode_labels requires exactly seven unique Pack-scoped labels in that canonical order (contracts.py:271–286). This correctly prevents treating, for example, P1::Analyte_1 and P2::Analyte_1 as the same chemical class.

The paired-transfer scorer in paired_transfer.py:500–514 uses that Pack class order and requires all seven true classes. The main runner records per-class recall and confusion matrix alongside BACC (run_7class_transfer_eval.py:148–160).

### 4.2 Missing-class handling is not uniform across reporting scripts

| Path | Missing true class in an individual fold/run |
|---|---|
| Canonical Torch helper, default / paired-transfer / M24 / EXP-025 | Rejected when require_all_true_classes=True |
| Canonical Torch helper with guard disabled | Unsupported class recall becomes 0 |
| EXP-026 control | Guard disabled to compute a diagnostic; missing-class runs are separately flagged invalid and excluded from context means; summary status is incomplete if invalid runs exist |
| M40 ensemble reporting | Calls sklearn BACC without a fixed seven-class label argument. sklearn averages recalls for classes present in that fold's true labels; a missing class can silently disappear from the fold denominator. Confusion-table display reindexes all labels separately, but that does not change the already computed BACC |
| analyze_7class_transfer_failures.py custom helper | Fixed seven-element recall vector; missing true class receives 0 and remains in the macro denominator |

**Finding:** an identically named balanced_accuracy field is not sufficient to guarantee identical denominator semantics across the repo. For any fold-level score intended to be a seven-class Pack metric, either require all seven true classes or explicitly define the missing-class rule. In particular, M40's fold_mean_bacc needs a visible support/invalid-context guard before it can be treated as a seven-class context statistic.

## 5. Реальная агрегация Pack и направлений

There is no one repository-wide aggregation formula.

| Pipeline | First aggregation level | Pack aggregation | Direction aggregation |
|---|---|---|---|
| Main run_7class_transfer_eval.py | Per run / fold BACC | _aggregate groups by Pack, direction, variant and model; it does not combine Packs | A→B and B→A remain separate; report explicitly says Pack aggregation is not combined (755–756) |
| EXP-025 | Pool the date-held-out OOF predictions within one Pack×train-sensor×eval-sensor×seed; compute BACC on that pooled OOF set | cross_by_pack averages cross-sensor aggregate rows inside each Pack; global equal_weight_cross_sensor_bacc_mean averages aggregate rows across Packs/directions/seeds | Two cross-sensor orientations remain separate rows until the global row-mean; they are not first collapsed into an official BA1/BA2 component |
| EXP-026 same-sensor control | BACC per held-out run/date/seed | Mean valid run BACC per Pack×configured control direction | Then equal mean of the 8 Pack×direction context means if all contexts have valid means; a separate raw run-row mean is also written |
| M24 | BACC per outer date×direction×seed, single Pack | No four-Pack aggregation inside runner | Overall mean across runs plus explicit by_direction means (run_m24...:536–548) |
| M40 | BACC per (direction,date) fold and pooled BACC over concatenated rows | equal_pack_strict / equal_pack_nonstrict averages the four selected per-Pack fold_mean_bacc values | Per-Pack fold_mean_bacc already mixes direction×date fold scores; separate by_direction is also calculated, but the equal-Pack scalar does not retain direction as a separate dimension |

### Consequences

- **Equal-Pack averaging exists as internal code** (M40 lines 147–150) and is specified as an internal research summary in EXP-025 preregistration. Its existence does not prove that the official evaluator uses that rule.
- EXP-025's equal-weight cross-sensor mean is an average over Pack×direction×seed OOF aggregate rows. It is not necessarily the same thing as “compute one BA per Pack and average four Packs”; it includes multiple direction/seed rows per Pack.
- M40's equal_pack_* value first averages date×direction fold metrics inside each Pack, then averages four Pack scalars. Its within-Pack weighting is fold-cell weighting, not pooled-sample weighting. This is a defined **internal** statistic, but it is not shown to be the Q112 procedure.
- M24's mean of outer run rows weights each date×direction×seed fold equally. EXP-025 instead pools OOF rows across dates before computing each Pack×direction×seed BACC. These two methods can yield different values even on the same broad cohort.
- run_7class_transfer_eval.py explicitly reports Pack and direction separately, and says official aggregation is pending (755–756, 820–828). This is consistent with diagnostic reporting rather than an official score adapter.
- The M30 aggregation script (team3_m30_aggregate.py:33–75) reads each Pack's summary and packages the four Pack summaries; it does not calculate BA1, BA2 or T.

## 6. Обработка направлений A→B и B→A

- The main transfer runner iterates the two orientations and emits separate rows. Its transfer summary key contains pack, direction, variant, model (run_7class_transfer_eval.py:922–926).
- EXP-025 groups results by train_sensor, eval_sensor; A→B and B→A are distinct aggregate rows. The global cross-sensor mean averages those rows but does not define an official direction weighting.
- M24 reports separate A→B and B→A means, then also reports an overall mean_bacc across all runs. That overall value weights the available date×direction×seed run rows equally.
- M40 computes per-direction summaries but its Pack-level fold_mean_bacc and equal-Pack headline combine direction×date cells. The script does not identify this as an official BA1/BA2 direction mapping.
- W0050 shared-table row 4 says both transfer directions are of interest, while explicitly noting that the answer does not resolve BA1/BA2 or four-Pack aggregation. The active organizer record's Q4 entry also marks exact aggregation open.

**Conclusion:** the repository evaluates both directions for research, but it does not establish whether the official score expects two directional scores, an average across directions, a direction selected by source/test role, or another rule.

## 7. Q112 — primary-source investigation

### What was found

- W0095 Section “Correction note — Q112 lead retained as partial evidence” records the substance of Q112 as: “macro Balanced Accuracy over the seven classes is computed per Pack, then averaged across the four Packs” (W0095:169–180).
- That same correction note says the exact primary Q112 source row and scope were **not present** in the MOX-scoped files opened during W0095. It explicitly limits the retained statement to a PARTIAL / PROVISIONAL aggregation clue.
- W0050 states that the shared organizer inventory rows 1–115 contain multiple participants' questions, do not provide reliable row authorship, and a row number must not be attributed to MOX without separate evidence (W0050:9–18).
- The current project-scoped organizer record contains two supplied ASR meeting fragments Q18–34 and Q38–59, not Q112. The transcript-reconciliation note identifies these as the complete transcript set available for that reconciliation. Q11 and Q15 in the historical QA register remain unresolved on BA1/BA2 calculation and source-held-out / target-test / aggregation mapping (ORGANIZER_QA_REGISTER_2026-12-21.md:28–43).

### What cannot be established

| Q112 question | Audit result |
|---|---|
| Exact original answer wording | **UNKNOWN.** Only a handoff's paraphrased substance is recorded in W0095; the primary Q112 row/file was not found |
| Primary source location / row | **NOT FOUND** in the reviewed repo files |
| Recipient / who was answered | **UNKNOWN** |
| Was it an official scoring clarification or internal reporting guidance? | **UNKNOWN** |
| Does it apply to BA1 and BA2 separately? | **UNKNOWN** |
| How are A→B and B→A handled? | **UNKNOWN** |
| Does it specify whether directions are averaged before Pack aggregation? | **UNKNOWN** |
| Does it cover all calibration modes / options (1)–(3)? | **UNKNOWN** |

Do not quote the W0095 paraphrase as a verbatim organizer answer, do not infer that the MOX team asked Q112, and do not implement equal-Pack aggregation as an official scoring rule on this evidence alone.

**Q112 disposition:** partial clue retained; primary source and scope unverified. It reduces uncertainty only about a possible Pack-first aggregation approach. It does not resolve the direction step, BA1/BA2 mapping, mode accounting, or official status.

## 8. Сопоставление фактического кода с W0095

| W0095 requirement / rule | Actual implementation | Audit result |
|---|---|---|
| BA is macro recall over all seven classes within one Pack | Canonical Torch metric + Pack-scoped class order implement this; strict callers require all true classes | **ALIGNED** on canonical path |
| Keep Pack-local class suffixes separate | pack_class_order and encode_labels require one Pack prefix | **ALIGNED** in canonical PyTorch contracts; legacy pooled-label paths must remain excluded from Pack-local score claims |
| Show A→B and B→A separately | Main runner, EXP-025 and M24 preserve directional rows/means | **ALIGNED** as research reporting |
| Show support/recall and incomplete contexts | Canonical scorer returns support/recall/confusion matrix; EXP-026 flags missing-class runs | **PARTIAL** across all reporting paths; M40 fold scorer can omit absent classes silently |
| Internal equal mean over four Packs is permitted only with exact denominator and explicit direction aggregation | EXP-025/M40 have internal equal means, but they use different underlying aggregation units and M40 mixes direction×date inside each Pack scalar | **PARTIAL**; acceptable as labelled internal statistics, not interchangeable |
| Official BA1/BA2/T must follow confirmed Pack/direction/mode accounting | No code found computing BA1, BA2 or T from Pack/direction results | **OPEN / NOT IMPLEMENTED** |
| WASS must not be invented or presented as official | WASS is not defined; two research-runner limitation strings still mention “official Target WASS/BACC” | **TERMINOLOGY CLEANUP NEEDED** |
| Q112 must be supported by primary provenance before scoring adapter freeze | Only a secondary paraphrase in W0095; no primary row | **OPEN** |

## 9. Терминология отчётов и scripts

| Location | Current wording / issue | Safer wording for future reports |
|---|---|---|
| docs/W0092_TEAM_ITERATION_1_2026-12-29.md:40–46 | “M24/M25/M26 are cross-sensor Source BA2 proxies only.” Even with “proxy”, BA2 is an official score component and this suggests a role mapping not established by the protocol | “M24/M25/M26 are internal cross-sensor Source BACC diagnostics; they are not official BA2 or T.” |
| scripts/team5_m38_finalize.py:386–392 | “Strict Source-only cross-sensor proxy (BA2-like)” followed by a disclaimer that it is not official BA1/BA2/WASS. The disclaimer is good, but “BA2-like” invites false equivalence | “Strict Source-only cross-sensor BACC diagnostic; not official BA2.” |
| scripts/run_m24_packlocal_m22_source_cv.py:591–596 | Limitation says “not official Target WASS/BACC.” This is a disclaimer, not an official score claim, but WASS is undefined and should not be repeated | “Source OOF BACC; not an official BA1/BA2/T score. WASS is undefined in the official materials.” |
| scripts/team_m25_pt005_vs_pt004_runner.py:445–453 | “not official Target BA/WASS.” Again, WASS should not appear as if it were an official metric | “Source-only date-held-out BACC diagnostic; not official BA1/BA2/T.” |
| scripts/run_7class_transfer_eval.py:755–756, 820–828 | Report title “Strict zero-shot transfer (paired target TEST)” uses “target TEST”, but the script itself says Pack aggregation is not combined and official aggregation remains pending | Keep per-Pack/direction BACC, but label explicitly “paired cross-sensor research evaluation; not official BA2/T until protocol mapping is confirmed.” |
| submission/runs/cmd_train/report.md:10–14 and submission/runs/smoke_full/train/report.md:10–14 | “Strict zero-shot transfer (paired target TEST)” and “Balanced Accuracy” tables have no visible official-score scope in the section heading | Add a report-level disclaimer in future generated reports: “historical experiment result; per-Pack/direction Source diagnostic; not official BA1/BA2/T.” |
| docs/EXP-025_PT005_PACK_LOCAL_SOURCE_CV_PREREGISTRATION.md:74–82 | “Source OOF” and equal-weight Pack/direction/seed mean are internal preregistered aggregation terms | Retain, but always prefix “Source OOF / research-only” and define that each Pack×direction×seed BACC is computed on pooled held-out OOF predictions |
| scripts/team6_m40_ensembles.py:147–150 | equal_pack_strict / equal_pack_nonstrict are internal names without the full weighting definition in the field name | Prefer names such as source_internal_equal_pack_equal_direction_date_fold_mean_bacc; include per-Pack, per-direction and support detail |

No Python scoring file found that creates variables or fields named official BA1, BA2 or T and computes the competition score. Matches for WASS in the reviewed Python code are limitation strings, not a scoring formula. The top-level formula exists in official documentation; it is not implemented in the research runners.

## 10. Расхождения / ошибки, которые требуют внимания

1. **M40 missing-class denominator:** fold-level sklearn BACC is calculated without an explicit seven-class support guard. For a fold missing a true class, sklearn may omit that class from the denominator while the confusion matrix display separately shows zero support. This can make the fold BACC not comparable with the canonical fixed-seven-class definition. No historical result is recomputed or invalidated by W0096; this is a code-path risk to address in a separately authorized maintenance task.
2. **Different aggregation estimands:** EXP-025 pooled OOF BACC, M24 mean fold/run BACC, EXP-026 equal mean of Pack×direction contexts, and M40 fold-mean/equal-Pack are not the same statistic. Comparing them as if they were a common “overall BACC” is invalid without matching their calculation units.
3. **Equal-Pack is internal, not official:** current scripts implement one or more equal-Pack averages, but their existence does not validate Q112 or prove official T aggregation.
4. **Direction aggregation is not fixed:** code produces both directions and sometimes averages them internally, but the official order of direction and Pack aggregation remains UNKNOWN.
5. **BA2-like terminology:** Source cross-sensor experiments use two Source sides. They do not automatically become the official other-sensor BA2 evaluation component.
6. **WASS appears in disclaimers:** the code does not calculate it, and official sources reviewed do not define it. Remove it from future scoring labels and limitation strings.

## 11. Рекомендации без изменения кода

1. Do not implement or publish an official BA1/BA2/T value until written Pack × direction × mode accounting is confirmed. Use NOT COMPUTABLE / R1 OPEN rather than guessing.
2. Preserve canonical Pack-local seven-class scoring: fixed class order, per-class support/recall, 7×7 confusion matrix, and fail-closed missing-class rule for any context intended to report seven-class BA.
3. Keep Source OOF, Source-DG, non-strict both-Source, same-sensor controls, historical local Target holdout, and official BA1/BA2 as separate metric families.
4. Name every internal mean by its actual estimator: pooled OOF, run/fold mean, Pack×direction context mean, or equal-Pack mean. Include denominator, number of Packs, directions, seeds/folds, support policy and Q40/protocol qualification.
5. For future sklearn reporting, validate all seven Pack-local true classes before calling Balanced Accuracy, or explicitly mark incomplete contexts unscorable. Do not let a missing class silently drop from the denominator.
6. Replace BA2-like / Source BA2 proxy with Source cross-sensor BACC diagnostic. Remove WASS from future output labels; where necessary explain that WASS is undefined.
7. Keep A→B and B→A in separate rows. Any subsequent aggregate must state whether directions are equal-weighted, pooled by sample, or kept separate.
8. Obtain the Q112 primary source (original row or written organizer reply with its context and recipient) and ask one specific confirmation: does the per-Pack seven-class average apply separately to BA1 and BA2, and how are A→B/B→A mapped into those two components?
9. Preserve historical reports and numbers. Any future terminology or code hardening must be a new, separately approved maintenance task.

## 12. Статус R1 и следующий безопасный шаг

**R1: PARTIAL.**

Confirmed:
- BA1 = Balanced Accuracy on the source sensor.
- BA2 = Balanced Accuracy on the other sensor.
- T = 100 × (BA1 + BA2), range 0–200.
- Seven-class Pack-local macro recall is the internal BACC definition in the canonical Torch path.
- Research code separately reports both A→B and B→A.

Still UNKNOWN:
- exact BA1/BA2 Pack aggregation;
- whether equal Pack weighting applies to both BA1 and BA2;
- whether A→B/B→A are separate BA components, averaged within BA2, or otherwise mapped;
- option (1)/(2)/(3) score accounting and calibration inclusion/exclusion details;
- primary Q112 source, exact text, recipient and scope;
- official WASS definition (none found; do not use).

**Next safe step:** request/recover the original Q112 row or written organizer response and obtain explicit confirmation of BA1/BA2 × Pack × direction × option aggregation. Until then, keep reporting Pack×direction×class Source diagnostics and do not implement an official-score aggregator.

## 13. Verification and restrictions

- Reviewed mandatory W0094/W0095, active project organizer answers, W0075/W0076/W0092, official task/regulation text extracts, scoring functions and reporting scripts.
- Static search of scoring Python files found no implementation of official BA1, BA2 or T; only research BACC calculations and limitation/disclaimer strings.
- Q112 primary source was not found in the reviewed repository files. Its secondary paraphrase remains provisional.
- No raw CSV, prediction CSV, cache tensors, checkpoint, Target or Target-derived file was opened in this task.
- No script, model, experiment, preprocessing, cache build, test, training, inference or calibration was run.
- No scoring code, configuration, historical report or experiment artifact was changed.
- Git read-only inspection only; no reset/clean/checkout/rebase/stage/commit/push.
- Created: docs/W0096_OFFICIAL_SCORING_IMPLEMENTATION_AUDIT_2026-12-29.md.
