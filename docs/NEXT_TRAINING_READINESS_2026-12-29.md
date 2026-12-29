# NEXT TRAINING READINESS — 2026-12-29

**Итоговое решение: НЕЛЬЗЯ НАЧИНАТЬ НОВОЕ ОБУЧЕНИЕ НА РЕАЛЬНЫХ ДАННЫХ.**

**Область решения:** новые real-data training/OOF/inference/calibration/cache rebuild и изменения preprocessing. Target, Target labels, Target features, Target statistics и Target-derived artifacts остаются закрытыми. Этот документ — read-only reconciliation существующих артефактов и design review; он не является разрешением на эксперимент.

**Статус доказательств:** Q40 engineering implementation W0074–W0084 завершена; synthetic и E2E software validation зафиксированы как PASS. Это не предмет для повторной реализации. Отдельно: в проверенных артефактах репозитория не найден полный реальный timestamp-bounded annotation/review/adjudication/governance package с cross-Pack × A/B validation; это статус H1 evidence, а не статус реализации Q40. W0036 остаётся активным.

---

## 1. Executive decision

### 1.1 Почему обучение пока запрещено

Следующие условия не выполнены:

1. **Q40 engineering implementation — COMPLETE; H1 real-evidence gate — OPEN / NOT PROVEN.** Сам Q40 реализован в W0074–W0084: V-sweep masks, timestamp annotation/review/adjudication primitives, aggregate attestation, exact grid mapping, Q40-aware builder и защищённая provenance-bound training/inference boundary; synthetic и E2E validation отмечены PASS. Отдельно в доступных отчётах не найдено полного реального timestamp-bounded annotation/governance package с независимой проверкой по всем Pack × A/B. Это не означает, что Q40 нужно реализовывать заново.
2. **H2 — BLOCKED.** Нет независимого, отдельно разрешённого Target evaluation cohort/interface. Старый локальный Target holdout уже использовался для M18/M20/M22 и непригоден для повторного выбора модели.
3. **H3 — PARTIAL / NOT FROZEN.** Шаблон W0086 и синтетические протокольные проверки существуют, но не заморожены точные cohort IDs, folds, seeds, uncertainty estimator, failure policy, GO/STOP thresholds и режим официальной оценки.
4. **H4 — BLOCKED.** Исторические runtime измерены, но compute cap не согласован; runtime нового Q40-aware real pipeline и его полного Source fold plan не измерен.
5. **R1 — PARTIAL / BLOCKED.** Формула T из официальных материалов зафиксирована, но BA1/BA2 aggregation по Pack/direction и calibration scoring rules не определены достаточно точно.
6. **R2 — BLOCKED / UNKNOWN.** Физическое соответствие experiment IDs ↔ sensor A/B ↔ physical chip/board и mapping p1/p2/p3 ↔ semantic phases не подтверждены.

Восьми gates W0036 должны быть проверены как единый approval contract. Наличие W0091/W0092 не означает, что эти gates пройдены: W0091 документирует узкую авторизацию конкретных Source-only пилотов 28.12.2026; W0092 документирует уже завершённые Source-side итерации 29.12.2026. Их legacy feature paths помечены Q40_UNVERIFIED. Они не дают общего разрешения на следующий запуск и не разрешают Target.

### 1.2 Что можно утверждать о качестве сегодня

| Результат | Число | Фактический режим | Что это НЕ означает |
|---|---:|---|---|
| M34 Pack_4 | BACC 0.6571; A→B 0.6587; B→A 0.6556 | Non-strict both-sensor Source augmentation; Pack_4 only; 3 dates / 18 outer runs | Не strict zero-shot, не all-Pack score, не Target/official score; Q40_UNVERIFIED |
| M30 all-Pack | Equal-Pack mean 0.4793; P1 .4499 / P2 .4694 / P3 .5371 / P4 .4609 | Non-strict both-sensor Source augmentation | Не strict zero-shot и не Target |
| M24 Pack-local M22 | Equal-Pack mean 0.2852; P1 .3165 / P2 .2720 / P3 .3697 / P4 .1826 | Date-held-out cross-sensor Source diagnostics, PT-004; cohort limitations | Не официальный Target score |
| EXP-025 actual Source OOF | Equal-weight 8-context mean 0.281841 | PT-005 cross-sensor Source OOF | Не Target BACC |
| EXP-026 matched Source control | Same-sensor .487901 vs cross-sensor .283834; delta −.204068 | Matched Source comparison, 2,863 common IDs | Не доказательство абсолютного same-sensor ceiling и не causal explanation |
| M18 historical Target | BACC .406282 | Historical strict-zero-shot label; local Target holdout later reused | Не независимая финальная оценка и не Q40-compliant result |
| M22 historical Target | BACC .403021 | Historical strict-zero-shot label; same reused local holdout lineage | Не прирост к M18; не независимая оценка |
| Owner-provided current reference | около .374 | В исходном задании указан как strict zero-shot equal-Pack BACC | Run ID / aggregation lineage не удалось однозначно связать с перечисленными в W0092/M43 метриками; не смешивать с M18/M22 Target BACC или Source OOF |

**Вывод по KPI:** 0.90 не достигнут. На текущих доказательствах нет подтверждённого научного маршрута к BACC 0.90. M34 — локальный non-strict сигнал для Pack_4, а не основание объявлять, что проект приблизился к 0.90 во всех Pack или на независимом Target.

---

## 2. Repository and execution boundary

### 2.1 Фактическое состояние локального репозитория

Проверка выполнена в локальном клоне, доступном через подключённый Windows-компьютер.

| Поле | Фактически увидено |
|---|---|
| Repository path | C:\Users\User\Desktop\гит хакатон\sber-hakaton-git |
| Active branch | research/exp026-aggregate-review-20261226 |
| Local HEAD | c3b1653c1c74f6542f1866409dcc88d1e810daae |
| Branch upstream | origin/research/exp026-aggregate-review-20261226 |
| Upstream relation | local branch behind upstream by 46 commits |
| Cached origin/main ref | 6230bf8241a7b7a48a613c85eafed8d88b86f24e |
| Cached origin/research ref | 6c4d9506b445a3cd3cc8e2b3ed17c539cd4b379b |
| Working tree before readiness-file creation | 529 porcelain entries; 0 staged entries |
| Readiness document before this task | absent |

Remote-tracking refs выше — локальный снимок refs, а не утверждение о live remote state: fetch не выполнялся. Текущая папка не находится на main. Она содержит значительное количество tracked modifications, deletions и untracked source/docs/artifacts. Существующее удаление 1234.webm, изменения AGENTS.md и прочие пользовательские файлы не затрагивались.

**Git safety:** не выполнялись checkout, fetch, pull, reset, clean, rebase, merge, add, commit, push или удаление файлов. Создаётся только новый документ по требуемому пути. Никакие существующие артефакты не перезаписываются.

### 2.2 Проверенные материалы

Прочитаны: AGENTS.md; COMPETITION_MISSION.md; PROJECT_CONTEXT.md; PROJECT_STATUS.md; CHATGPT_HANDOFF.md; WORK_PLAN_PYTORCH_ONLY.md; RESEARCH_EXECUTION_EFFICIENCY_2026-12-27.md; MASTER_PROJECT_CHECKLIST.md; M43_READ_ONLY_AUDIT_2026-12-29.md; W0036 strategy reset; W0044–W0049 Q40 trace/annotation/governance contracts; Q40_TARGET_FEATURE_ELIGIBILITY_CONTRACT; W0051–W0081 relevant clarification, implementation and preregistration reports; W0082–W0090 technical completion; W0091 Source-only pilots; W0092 team iteration; scoped organizer answers and open-question register.

Reviewed M43 reconciliation of M22, M27–M34, M40–M42, M9.4 and M11. W0092 adds the newer M25/M26/M27–M34 Source diagnostics and the engineering/data audit. Historical run artifacts were used through their summaries and reports; no raw Target artifacts were opened.

### 2.3 Explicitly not performed in this review

- No Target raw files, labels, features, statistics, caches, predictions or checkpoints were opened.
- No new real Source CSV, feature cache, sample-level prediction or model tensor was read for this review.
- No training, OOF, inference, calibration, adaptation, cache rebuild or real-data diagnostic was launched.
- No preprocessing or production classifier change was made.
- No unit tests, smoke tiers or synthetic candidate tests were launched during this review.
- No new metric or BACC was computed.

---

## 3. H1 / Q40 — evidence audit

### 3.1 Organizer semantics that are established

The organizer answers in W0046/W0073 and the scoped organizer register establish the following semantic rules:

- Semantic phase order is purge → analyte → air. UserLabel alone is not sufficient to determine sample-level feature eligibility.
- Only informative V-shaped cooling/heating sweeps are eligible. The physical shape is peak immediately before the minimum → minimum → next peak.
- Gas replacement/purge, service holds around 300 °C, the short 390→295→300→390 service loop, transitions and unstable service segments must be excluded.
- Ordinary informative V-sweep cooling/heating crossings near 300 °C remain eligible. A blanket temperature crop around 300 °C is wrong.
- The approximate 175 °C setpoint is descriptive, not a universal cutoff. V-sweep points below 200 °C are allowed.
- Service exclusions apply to every modality, including BME688_H.
- MOX ADC-censored values are missing at the affected channel; the entire temperature position/sweep must not be deleted solely because one MOX channel is censored.
- The three semantic phases can each contribute their own informative V-sweep. The organizer-permitted compensated response includes analyte minus the mean of the two air-segment V-sweeps.
- BME is optional. Missing/all-zero BME must not break the pipeline.

These are verified as **organizer semantics**. They are not verified real-sample timestamp boundaries.

### 3.2 Evidence table

| Claim / physical rule | Existing evidence and source | Pack / sensor coverage | Validation actually available | Status |
|---|---|---|---|---|
| Semantic order purge → analyte → air | Q13; scoped organizer register; W0046 | Project-wide semantics | Textual organizer answer; no physical p1/p2/p3 mapping | VERIFIED — semantic only |
| Valid event is peak → minimum → next peak, with cooling and heating legs | W0073; Q40 contract; W0048/W0078 code | Contract covers three phases; real Pack/side coverage absent | Synthetic extrema/leg tests; no independently annotated real trace | UNVERIFIED — real event boundaries |
| Exclude gas replacement, service holds, short loops and unstable transitions | W0046/W0073; Q40 contract | All Packs described qualitatively; no per-file event roster | Synthetic caller-supplied service masks; no real service detector or annotation corpus | UNVERIFIED — real exclusion |
| Service mask applies to MOX and BME688_H | W0073; W0074/W0078/W0084 implementation contract | All channels in synthetic tests; real BME traces not validated | Synthetic test path enforces common service exclusion | VERIFIED — software contract; UNVERIFIED — real data |
| Typical segment duration ~61 s; first ~20 s service subcycle; informative sweep roughly ~20–60 s | W0073 | Organizer description, not a per-Pack manifest | Timing is explicitly approximate; not a universal timestamp crop | VERIFIED — descriptive guidance only |
| Below-200 °C sweep samples remain eligible; no fixed 175/200 °C cutoff | W0073; Q40 contract; W0074/W0078 tests | Synthetic contract; no audited real annotations | Synthetic tests exercise below-200 °C eligibility | VERIFIED — semantic/code contract; UNVERIFIED — real event assignment |
| ADC censoring affects channel validity, not temperature eligibility | Q23/Q31; W0073; W0078 tests | Synthetic channel cases; Pack_4 raw audit summaries | Per-channel masking is tested synthetically; raw per-channel calibration is not certified | PARTIAL |
| PT-005 selected Source-A sweep traces look coherent on accepted windows | W0044 | P1=793, P2=411, P3=1,025, P4=634 accepted Source-A files; 2,863 files / 8,589 phase windows | Frozen selector: two monotonic 295–305 °C crossings after 500 ms median; max selected-window dwell .703 s | PARTIAL — accepted Source A windows only |
| PT-005 selector identifies every service event and handles ambiguous boundaries | W0044; Q40 contract | Both sides and rejected/ambiguous intervals not certified | W0044 explicitly does not prove complete service-event detection | BLOCKED |
| Pack_4 PT-004 support loss is explained by cadence sensitivity | W0092 DATA_SIGNAL_AUDIT | Pack_4 A/B Source records | At 50 ms cadence, absolute temperature delta > 0.2 °C corresponds to ~4 °C/s; lowering diagnostic threshold to .05 recovered 137/137 A cases; paired PT-005 restored 137 A + 18 B cases | VERIFIED — reported Source support diagnosis; not Q40 eligibility |
| PT-005 is a universal preprocessing replacement | W0092; M25/M26 reports summarized in W0092 | Contradicted across P3/P4 | PT-005 improved P4 support but lowered P3 M22 BACC by about .026 on matched cohort; results are Pack-dependent | NO-GO as universal promotion |
| Heating/cooling hysteresis and recovery are physically separated | W0047/W0054; M23 pilot; W0092 | Synthetic or limited Pack_3 Source pilot | Three-block Phase-Residual design exists; M23 A→B .1429 vs matched control .2811; B→A .2671 vs .1736, one date/one seed; no general gain | UNVERIFIED / exploratory |
| Timestamp gaps and incomplete sweeps have a validated real-data policy | W0092 data audit; W0078 fail-closed contract | One Pack_4 Source file rejected with 7.6 s timestamp gap; cross-Pack policy incomplete | Fail-closed synthetic checks exist; no agreed general cadence/gap policy or all-Pack empirical validation | PARTIAL / UNVERIFIED |
| Duplicate timestamps are semantically safe to reduce with keep_first | W0044 | Raw Source audit | 2,629,698 later duplicate-timestamp rows skipped; 2,169 later rows differed from first on audited UserLabel + mean-temperature signature | UNVERIFIED — duplicate policy requires adjudication |
| Humidity summaries exclude service periods | M24/M25/M26/M27–M34 audits; W0092 | Whole-phase and V-sweep variants differ | Whole-phase humidity summaries may include service zones; V-sweep-only summaries reduce this risk but rely on unverified boundaries | UNVERIFIED for legacy whole-phase; PARTIAL for V-sweep-only |
| BME missing/all-zero fallback is physically and numerically safe | Organizer Q38/Q40; M18 fallback; W0078 tests | Synthetic and historical research | Optional schema/fallback is tested; real Q40 masking and cross-Pack BME invariance not proven | PARTIAL |
| Real timestamp-bounded positive/negative annotation set exists | W0046–W0090; W0091/W0092 | No verified Pack × A/B annotation matrix | No real annotation package, independent review records or adjudicated event corpus identified | BLOCKED |
| Real reviewer identity and governance authority are authenticated | W0049/W0078 | No real registry supplied | Code checks a structural reference/allowlist; it cannot authenticate a person, organization or signature | BLOCKED |
| Q40 eligibility proven across all Packs and both sensor sides | W0044, W0078–W0090 | W0044: Source A accepted windows only; W0092: Source support audit, not annotation audit | No real timestamp-bounded labels + adjudication across all Pack × A/B | BLOCKED |

### 3.3 Interpretation of the Q40 implementation

The engineering sequence has advanced materially:

- W0074 implements segment-local V-sweep mask primitives, caller-supplied extrema and service masks, channel-specific validity and an averaged-air contrast.
- W0048/W0049 implement timestamp-bound annotation schemas, dual-review comparison and adjudication workflow.
- W0078 implements a fail-closed three-phase aggregate attestation and canonical digest.
- W0079 binds raw/Timestamp/config/mask/tensor provenance for a legacy research boundary, but its original grid mapping is a conservative envelope and is not sufficient for exact interpolation support.
- W0082/W0084 add exact raw-index-to-grid spline-weight mapping and a Q40-aware builder that applies Q40 masks before filtering/interpolation.
- W0083 protects dataset/trainer/checkpoint/inference entry points against naked tensors and unverified provenance.
- W0087/W0090 report synthetic end-to-end validation and engineering regression results.

The critical distinction is that these controls validate the **software contract using synthetic evidence**. They do not generate or validate real event annotations. The W0084 pipeline has not been exercised on an independently annotated real Pack × sensor matrix. The synthetic end-to-end test does not perform an optimizer step. The protected pipeline keeps target_feature_eligible=False.

**Q40 implementation disposition: COMPLETE (W0074–W0084; synthetic/E2E checks PASS). H1 real-evidence disposition: OPEN / NOT PROVEN in the reviewed artifact set.** Do not repeat Q40 implementation work. The separate H1 question is whether real timestamp annotations, independent review/adjudication and physical event correctness have been evidenced for the actual Pack × A/B files. Do not label legacy PT-004 or PT-005 caches as Q40-compliant merely because the Q40-aware pipeline exists; the new protected path and the legacy cache are different pipelines.

### 3.4 Data-quality issues that need resolution before a Q40 source cohort can be frozen

1. **Cadence-sensitive support:** Pack_4 PT-004 was systematically losing support under a fixed per-sample delta threshold. PT-005 restored much of it, but PT-005 is a diagnostic reconstruction and produced Pack-dependent model effects.
2. **ADC censoring:** preserve channel-level masks. A censored R channel must not silently become a high resistance value, zero, or a deleted temperature interval. Pack_4 audit summaries indicate appreciable R1/R2 ADC-ceiling censoring below 200 °C; this requires explicit per-channel support accounting.
3. **Duplicate rows:** keep_first is not yet a justified universal semantic rule because a small subset of duplicate timestamps has conflicting label/temperature signatures. Do not silently choose another deduplication rule after observing model metrics.
4. **Timestamp gaps:** a 7.6 s Pack_4 segmentation gap caused one rejection. Define a pre-registered gap policy from acquisition cadence and physical segmentation before any new feature build.
5. **Humidity:** all-row/whole-phase humidity summaries can include service intervals. Only per-sweep humidity with the exact same independently validated service mask is a candidate.
6. **Temperature extrema:** the code consumes validated extrema; it does not establish that the real extrema correspond to the organizer's valid V-sweep. Multiple/noisy extrema, truncated peaks, incomplete return legs and service loops need labeled examples.
7. **Recovery/hysteresis:** preserve cooling and heating legs and post-air recovery as distinct physical observations. Do not collapse them into one curve or assume that a phase residual is automatically more invariant.

---

## 4. R2 — physical identification and class ontology

### 4.1 Identity register

| Entity | What can be stated | What remains UNKNOWN |
|---|---|---|
| Pack_1 experiment pair | exp150 / exp151 is the Pack_1 pair recorded in project manifests/Q14 reconciliation | Which exact experiment is physical A vs B; chip/board serials; bench identity |
| Pack_2 experiment pair | exp161 / exp165 | Same physical mapping questions |
| Pack_3 experiment pair | exp167 / exp168 | Same physical mapping questions; exact official 1,024-ID core membership is not locally established |
| Pack_4 experiment pair | exp171 / exp172 | Same physical mapping questions |
| Logical sensor sides | Software and manifests use Sensor A / Sensor B and file_A / file_B; A→B and B→A are separate logical transfer directions | A/B may not be equated to an identified physical chip/board without organizer crosswalk |
| Physical sensors/chips/boards | Not authoritatively identified in the reviewed records | Serial/model, hardware revision, sensor chip, measurement bench, whether a board was reused across Packs |
| p1/p2/p3 aliases | Semantic phase order is purge → analyte → air | Physical mapping of p1/p2/p3 to those phases is not confirmed |
| Pack-local Analyte_1…Analyte_6 | Each Pack has its own seven-class label space; air is the seventh class | Chemical names, concentrations and cross-Pack class equivalence |
| Independent hardware domains | Four Packs are experimental data partitions | The number of independent physical devices/domains cannot be inferred from Pack count |

### 4.2 Decision

- Keep class labels Pack-local. Never pool Pack_1::Analyte_1 and Pack_2::Analyte_1 as the same chemical class without an organizer-provided crosswalk.
- Do not use Pack count as a proxy for physical sensor-domain count.
- Do not infer sensor A/B from experiment ID order or p1/p2/p3 from phase labels.
- Source-DG across Packs is not scientifically interpretable as hardware-domain generalization until actual hardware identity is known. A separately registered Pack-local A/B transfer study remains possible after the other gates pass.
- The 1,025 local Pack_3 paired IDs are a Source research cohort used in W0091; the official recorded core is 1,024 and its exact member list is unresolved. The local cohort must not be described as the official core.

**R2 disposition: BLOCKED / UNKNOWN.**

---

## 5. Remaining organizer questions — do not repeat answered items

The active organizer record is ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md. The shared multi-team question table, ORGANIZER_QA_APPLICABILITY archive and ORGANIZER_BLOCKER_FOLLOWUP archive are not authoritative MOX question lists. The questions below are narrow unresolved requests only.

### Q1. Official BA1/BA2 aggregation and exact score calculation (R1)

**Already known:** official documents state BA1 and BA2 and T = 100 × (BA1 + BA2); the technical scale is 0.01 BA per point and maximum T is 200. W0092 validator review found no WASS term in official PDFs. Do not calculate or report WASS.

**Ask:**

> Please provide the exact calculation order for BA1 and BA2 in the official evaluation. Are recalls and Balanced Accuracy computed separately by Pack and transfer direction and then macro-averaged with equal Pack weights, pooled over all measurements, or aggregated in another way? Please specify the role of same-sensor controls, provide a numerical example with unequal Pack sizes, and confirm whether each submitted calibration option is scored separately or contributes to one combined T.

### Q2. Exact calibration roster and scoring exclusion (R1)

**Already known:** organizers described three input regimes; option 1 reserves part of an unlabeled one-Pack batch, option 2 uses selected labeled synchronized target examples, option 3 uses synchronized Source/Target pairs. Five synchronized pairs were described as a good amount, preferably concentrated on 1–2 analytes. Selected calibration examples in options 2/3 are excluded from BA. Official evaluation input is one Pack; the earlier cross-Pack-pair proposal was rejected for that path.

**Ask:**

> For each supported option, what is the exact allowed calibration count and composition, including whether air is required and whether examples may span more than one analyte? Please confirm the exact rule for excluding calibration measurements from BA and whether any cross-Pack-derived statistics or pairs are prohibited in every official option. Please state whether the outputs are scored independently.

Do not re-ask whether the team must submit only one option: W0075 says to submit all supported options and state the expected best one.

### Q3. Physical hardware and signal alias crosswalk (R2)

**Ask:**

> Please provide a machine-readable table mapping exp150, exp151, exp161, exp165, exp167, exp168, exp171 and exp172 to the physical sensor/chip and board identifiers, including hardware revision or bench where available. Please also provide the mapping, if one exists, from p1/p2/p3 signal aliases to purge/analyte/air semantic phases. We will keep A/B and p1/p2/p3 as logical unknowns until this crosswalk is supplied.

### Q4. Timestamp-bounded Q40 edge-case examples (H1)

**Already known:** the V-sweep semantic definition and service exclusions are answered. This is not a request to repeat the meaning of Q40.

**Ask:**

> To validate the event mask, could you share timestamp-annotated examples from each relevant Pack and both experiment sides showing (a) a valid cooling/heating V-sweep, (b) a 300 °C service hold or gas-replacement interval, and (c) an ambiguous/incomplete or noisy-extrema case? Please include the Timestamp axis, segment/phase, event start/end indices or timestamps, temperature extrema and the intended per-channel eligibility. Examples should also show an ordinary valid crossing near 300 °C and a below-200 °C region where the MOX value may be ADC-censored but the temperature position remains part of the sweep.

### Q5. Official cohort rosters and paired-ID asymmetries (H3/R1)

**Ask:**

> Please provide the exact official paired measurement-ID roster for each Pack, including the official 1,024-member Pack_3 core and the rule for its one-ID difference from the local 1,025-pair Source roster. Please also confirm the intended paired intersection for Pack_2 (415 versus 411 in the current A/B Source manifests) and Pack_4 (635 planned versus 634 current PT-005-ready pairs), including whether segmentation/support failures are excluded or expected to be handled differently.

This is needed for final cohort hashes and reproducible evaluation, not for relabeling historical research outputs.

### Q6. Promised additional two-chip dataset (H2)

**Ask:**

> You previously mentioned an additional synchronized dataset from two other physical chips for participant self-validation. Has it been collected and will it be distributed? If so, please specify the sensor/chip identities, Pack/chemistry labels, timestamps, annotation status, exact permitted purpose, and whether it is an untouched one-time self-check or may be used for model development.

Until supplied and explicitly authorized for the evaluation role, it is not an independent Target evaluation set.

### Q7. Runtime environment (secondary)

**Ask only if the official runtime remains unconfirmed:** whether evaluation is Windows 10/11, Ubuntu 22.04+ or either, and whether Python 3.12.1 is acceptable. The local Python 3.12.1 environment is technically tested; local environment readiness is not the same as organizer runtime confirmation.

---

## 6. H3 — preregistration readiness

### 6.1 Confirmed or already implemented design constraints

| Item | Current state |
|---|---|
| Seven-class order | air + six Pack-local analyte labels; no cross-Pack pooling |
| Unit of observation | One measurement/sample; not a time-series row |
| Transfer directions | A→B and B→A reported separately |
| Strict zero-shot | Fit only on source TRAIN; no Target features, labels, statistics, calibration or pseudo-labels |
| Same-sensor controls | Diagnostic controls, not cross-sensor transfer results |
| Source-only folds | Whole-date held-out design exists as a research template |
| Candidate/control parity | Same cohort, folds, masks, directions, class order and seeds required |
| Preprocessing fit | All learned preprocessing/normalization/classifier parameters fitted on the permitted TRAIN subset only |
| Target label access | Protected post-hash API exists; not exercised here |
| Calibration/evaluation disjointness | Split/roster checks exist in code and synthetic tests; exact official roster/count is unresolved |

### 6.2 Items that must be frozen before any future training

| Preregistration field | Readiness | Required freeze |
|---|---|---|
| Cohort IDs per Pack and sensor side | NOT READY | Exact source manifests, paired intersection, inclusion/exclusion reasons and SHA-256 roster |
| Pack_3 membership | NOT READY | Distinguish local 1,025 from official 1,024; do not guess omitted ID |
| Pack_2/Pack_4 asymmetries | NOT READY | Explain 415/411 and 635/634 and define the eligible paired cohort |
| Q40 annotation/mask package | BLOCKED | Real reviewed annotations, adjudication, governance and cross-Pack × A/B validation |
| Fold assignments | PROJECT PROPOSAL | Date-held-out outer folds plus inner selection confined to outer TRAIN; freeze exact sample/date manifest |
| Seeds | PROJECT PROPOSAL | 42/43/44 are a historical template, not yet frozen for the new candidate |
| Strict vs non-strict protocol | NOT READY | Separate preregistrations, training data access and score tables |
| Primary metric / aggregation | BLOCKED | R1 organizer clarification; no locally assumed official aggregation |
| Per-class reporting | READY as code | BACC, per-class recall, confusion matrix, macro-F1 secondary; define missing-class behavior |
| Confidence intervals | NOT READY | Predefine paired date-cluster uncertainty; report individual date folds because P2 has only two eligible dates |
| GO/NO-GO | NOT READY | Freeze minimum equal-Pack improvement, direction-specific non-inferiority, class-recall guardrails and stopping rule before results |
| Failed run policy | NOT READY | No post-result seed replacement, cohort edits or silent fold deletion; invalid/missing-class folds explicitly reported |
| Missing/censored data | PARTIAL | ADC per-channel masks, missing BME fallback, timestamp-gap and duplicate policies require fixed versions |
| Compute cap | BLOCKED | Owner-approved cap including preprocessing, fits, retries, wall-time and memory; no unbounded reruns |
| Independent evaluation | BLOCKED | H2 source/cohort, access roles, one-shot procedure, frozen checkpoint and prediction hash |
| Target use | FORBIDDEN NOW | No Target access until a distinct explicit authorization after the appropriate gates |

### 6.3 Recommended statistical protocol — proposal only

The following is a preregistration design recommendation, not an approved configuration:

1. Freeze a Pack-local cohort from the real Q40-validated sample roster. Never pool the same Analyte_i suffix across Packs.
2. Hold out complete measurement dates in the outer loop. Use inner date-held-out validation only within outer TRAIN for any epoch/model selection. Do not select epochs from outer TEST.
3. Evaluate A→B and B→A separately for every Pack. Report each date fold and seed, not only one mean.
4. Use the same sample IDs, Q40 masks, fold definitions and seeds for candidate/control comparisons.
5. Report primary BACC once R1 establishes the official aggregation. Also publish all seven class recalls, confusion matrices, macro-F1 and valid support counts.
6. Compute uncertainty on paired candidate-control differences using date as the resampling/cluster unit. Seeds are repeated fits, not independent samples. With only two dates in Pack_2, show each fold and treat any nominal confidence interval as weak.
7. Freeze a failure policy: no silent class omission; no replacement seeds after inspecting outcomes; no changing cohort, mask or gap policy after seeing outer TEST; retain failed attempts in the audit trail.
8. Keep strict zero-shot separate from non-strict both-sensor Source augmentation, Source-DG, few-shot calibration, target-specific PDS and UDA. Each regime has its own manifest, fit permissions and result table.
9. Keep the existing reused local Target holdout out of model selection. H2 must identify a genuinely independent and authorized final evaluation path.
10. Freeze a compute ceiling before execution. Use verified cache fingerprints and checkpoint/resume; do not rebuild or rerun without a material, registered reason.

**H3 disposition: PARTIAL / NOT FROZEN.** W0086 is a useful machine-readable draft, not a preregistration suitable for a new real-data fit.

---

## 7. H4 — compute budget

Existing measured operation times are useful planning evidence, not an approved cap:

| Historical operation | Measured time | Interpretation |
|---|---:|---|
| W0091 M24 Pack_1 | 147.18 s | Historical Source-only run |
| W0091 M24 Pack_2 | 81.09 s | Historical Source-only run |
| W0091 M24 Pack_3 | 513.13 s | Historical Source-only run |
| W0091 M24 Pack_4 | 110.95 s | Historical incomplete PT-004 cohort run |
| W0092 M25 Pack_4 PT-005 main | 262.23 s | 18 runs/variant; Q40_UNVERIFIED |
| W0092 M25/E1 reproduction | 313.83 s | 36/36 prediction hashes identical |
| W0090 clean-environment full pytest | 589.16 s | Engineering test suite, not model training |
| PT-005 Source cache build (historical) | 601.92 s | 5,736 files; must not be repeated without material reason |

The Q40-aware builder, exact mapping, annotation review and protected training path have only synthetic validation. Their real-data preprocessing/training cost is unknown. The W0091/W0092 runtime must not be extrapolated as a guaranteed upper bound for that pipeline.

**Required owner decision before H4 passes:** maximum wall-clock budget, allowed fit count, preprocessing/cache budget, number of retries, memory ceiling, checkpoint/resume rules and an unconditional stop condition. H4 remains BLOCKED until that cap is explicit and the intended run has a measured bounded preflight.

---

## 8. Scientific improvement strategy — evidence-led and protocol-separated

### 8.1 Existing results that constrain the search

- **M22:** source CV improved over earlier M13/M18 variants, but historical Target BACC did not improve: M18 .406282 vs M22 .403021. W0092's audit found that single-Pack M22 loss weights equal M13 inverse-frequency weights (`max|Δw|=0`); the measured uplift is attributed to humidity + residual-gate design, not an independent class-balancing effect. This is direct evidence that Source-CV gain alone is not a reliable Target proxy.
- **M23 Phase-Residual:** one Pack_3 date / one seed. A→B collapsed (BACC .142857 vs PT-005 control .281106); B→A improved (.267060 vs .173616). Not promoted.
- **M24:** Pack-local M22 equal-Pack .285208 vs M13 .264771, but equal-Pack 95% date-cluster delta CI [−.007, +.058] includes zero. Pack_3 was the strongest M22 case; Pack_4 PT-004 coverage was incomplete.
- **M25/E1:** Pack_4 PT-005 cohort of 634 improved over the matched PT-004 M22 reference, but this mixes builder/cohort effects; the M25 PT-005 M22+H result was .2479, A→B .2913 / B→A .2045. The fixed-30 diagnostic reached .3120; do not select it post hoc.
- **M26:** masked-summary + raw humidity gave LDA .4110 on Pack_4 PT-005/634, but best MLP was .2932; linear signal did not survive the small MLP. Raw all-row humidity is not Q40-safe.
- **M27:** PyTorch shrinkage-LDA parity with sklearn was established on 24/24 folds; V-sweep-only humidity BACC: P1 .2359, P2 .1837, P3 .2052, P4 .3847. Per-class recall collapses on multiple P1–P3 classes (including zero recall for selected analytes); P4 air recall is .923 but A1/A2/A5 remain weak. A useful PyTorch linear baseline, not a universal winner.
- **M30:** both-sensor Source augmentation produced .4499/.4694/.5371/.4609 across P1–P4, equal-Pack .4793. Non-strict regime. The M30 report marks its M22 V-sweep artifacts `INVALID_WITHHELD` because the 14 humidity features were fed in an order inconsistent with the frozen M18 schema; do not cite those M22 V-sweep values as valid evidence. M13 augmentation results remain valid.
- **M34:** Pack_4 only, .6571 with both-sensor augmentation + V-sweep humidity + per-sensor normalization + sensor-balanced batching. Ablation gains reported for this Pack: V-sweep humidity +.0446; per-sensor normalization +.0209; sensor-balanced batching +.0114. Three dates / 18 outer runs, no date-cluster CI. Non-strict and Q40_UNVERIFIED.
- **M42 Source-DG/FSEL:** local positive results on P1/P2, no P3 improvement; P4 exploratory .4416 was not confirmed by nested validation (nested FSEL .4140; nested LDA feature/humidity selection .4224). Sensor normalization alone was not a universal gain.
- **M9.4 few-shot:** tested one-analyte calibration n=1/2/3/5/10 across Pack_2/Pack_4, both directions, several corrections. Best average gain only around +.01 for Analyte_1, below pre-set +.02 GO; no stable all-Pack/direction gain and some class-recall losses over .05. Close the tested one-analyte bias/scale/affine/latent-bias recipe.
- **M11 cross-Pack PDS:** NO-GO. Best phase PDS .1541 vs baseline .2704; shuffled-pair control .1520; no context improved. This does not test target-specific PDS using authorized calibration pairs from the actual evaluation sensor.
- **M9.2 UDA:** DANN .2273 vs calibration-only .1909 but harmed B→A and several class recalls; Deep CORAL .1707. Do not repeat the same DANN/CORAL setup. MMD/InfoNCE implementations are synthetic-only, not evidence of real-data gain.

### 8.2 Candidate hypotheses

| Priority / hypothesis | Mechanism and defect addressed | Expected Pack/class effect | Baseline and evidence | Leakage / protocol risk | Experimental design after gates | GO criterion | Stop criterion |
|---|---|---|---|---|---|---|---|
| 1. Q40-validated V-sweep curve features | Remove gas-replacement/service contamination; restore real cooling/heating support; preserve per-channel measured support, temperature, conductance and response shape | Largest expected preprocessing benefit in P4 because PT-004 support failure was cadence-driven; class-specific benefit must be measured, not assumed | Matched PT-004 vs PT-005 diagnostics; M27 V-sweep baseline; M34 V-sweep feature ablation | High if masks are heuristic, labels/time boundaries leak into feature selection, or service data remain in humidity | First validate real Q40 annotations across all Pack × A/B; then compare same-fingerprint PT-004 control and Q40 builder on identical eligible IDs/folds | Q40 audit passes every Pack/side; support improves without service contamination; paired BACC and class-recall gains replicate | Any unresolved boundary, invalid interpolation support, non-reproducible mask, or one Pack/side failing annotation review |
| 2. M34-style both-sensor Source augmentation | Expose model to both logical sensor-domain distributions during Source TRAIN; reduce one-sided sensor shift | P4 has strongest observed effect; M30 suggests possible all-Pack gain, but Pack/direction/class effects may differ | M30 .4793 equal-Pack; M34 P4 .6571 | This is **non-strict**: opposite-side labeled Source samples are used. Synchronized counterpart leakage must be prevented by date/sample roster and exact split rules | Separate non-strict preregistration; compare single-source and both-source baselines on identical outer held-out dates, directions and Pack-local classes | Repeated paired gain across Packs/directions with no class collapse and independent validation under the exact permitted regime | If gains exist only on P4 or one date, CI spans zero, or any held-out counterpart enters training |
| 3. Per-sensor normalization | Reduce device baseline/scale shift with channel-wise normalization learned from permitted TRAIN data | Potentially stronger for P4; unknown classes; M34 P4 ablation positive but M42 showed non-universality | M34 +.0209 on P4; M42 SNORM alone not universally positive | Opposite-sensor or evaluation data used to estimate parameters changes the regime; test-time sample normalization must obey per-file deployment | Add one registered factor to the M34-style non-strict design; fit all learned statistics only on allowed TRAIN; per-file inference if required | Positive paired delta on more than one Pack and both directions, with preserved per-class recall | Pack-specific reversals or reliance on unavailable evaluation-batch statistics |
| 4. Sensor-balanced batching | Prevent the larger logical sensor side from dominating gradient updates | Candidate P4 gain only; class-specific effect unknown | M34 ablation +.0114 on P4 | Paired records from the same measurement must remain in the same split; balancing cannot duplicate validation examples | One fixed batch policy in same non-strict design; no sweep of ratios | Stable across seeds/date folds and no minority-class recall loss | Gain smaller than noise or only one fold/seed |
| 5. Source-DG / FSEL | Select features stable across known Source domains and reduce domain-specific nuisance features | P1/P2 had exploratory positive signal; P3 no gain; P4 unconfirmed | M42 P1/P2 gains; nested P4 failed to confirm exploratory .4416 | Any target distribution/statistics use moves outside strict zero-shot; Pack labels cannot be pooled chemically | Only after physical hardware mapping; nested selection entirely inside Source TRAIN; compare against fixed baseline | Nested gains across Packs with stable class recalls and no test-fold feature selection | No nested replication; selected feature set unstable or Pack-specific |
| 6. PyTorch MLP with a small residual branch | Preserve nonlinear class response while adding a constrained path for phase/reference or humidity residuals | Could help if residual signal is reproducible; M23 shows high direction asymmetry | M22 PyTorch MLP; M23 Phase-Residual negative A→B / positive B→A | Branch/gating choice can overfit dates; phase construction is invalid unless Q40 masks and provenance are enforced | Use one fixed architecture after Q40: M22 control plus one registered residual branch; no architecture grid | Improvement in both directions and multiple dates, with no dominant-class collapse | Either direction collapses or gain is confined to one date/class |
| 7. Metric learning / contrastive representation | Use synchronized Source pairs to make representations less sensor-specific while preserving Pack-local class identity | Possible shift benefit, but pair semantics and physical identity are not confirmed | W0061 MMD / W0062 InfoNCE are synthetic-only; M11 shuffled-pair result warns that pairing quality matters | Pair IDs, Pack-local class identity and date split must be strict; using Target pairs/labels makes it a calibration regime | One paired InfoNCE hypothesis only, Source TRAIN pairs only, date-held-out evaluation, same model baseline | Better cross-sensor Source BACC with class-preserving confusion and stable direction-level effect | No improvement over shuffled-pair control or class separation degrades |
| 8. Few-shot calibration | Correct a target sensor with a small labeled calibration set while keeping scored examples disjoint | Potentially improves only the calibrated Pack; no evidence of robust gain from tested one-analyte corrections | M9.4 NO-GO for tested bias/scale/affine/latent-bias variants | **Not strict zero-shot**; exact organizer k and roster unresolved; calibration samples must be excluded from BA | Only after R1/H2/owner authorization; freeze one exact calibration roster and evaluate remaining independent files once | Pre-registered improvement exceeding calibration cost and no material non-calibration class degradation | M9.4-like small gains, unstable direction results or class-recall harm |
| 9. Target-specific DS/PDS | Estimate actual sensor mapping from allowed paired calibration measurements | Not established; M11 only rejects cross-Pack PDS | M11 cross-Pack PDS NO-GO; target-specific PDS untested | Calibration pairs may be forbidden for strict mode; one-Pack evaluation restriction applies | Separate calibration regime using only explicitly authorized target-specific pairs; disjoint calibration/evaluation IDs; no cross-Pack proxy by default | Beats no-calibration and shuffled-pair control consistently | Fails pair-control, worsens recall, or calibration cohort overlaps BA |
| 10. UDA (MMD/CORAL/DANN) | Align unlabeled domain distributions while retaining label structure | Prior DANN/CORAL harmed some directions/classes; MMD/InfoNCE synthetic only | M9.2 DANN .2273, CORAL .1707; no stable benefit | Any Target batch statistics or target fitting is outside strict zero-shot; only separately permitted unlabeled-Pack regime | Do not repeat historical DANN/CORAL. Consider one pre-registered unlabeled one-Pack adaptation only if organizer mode + owner permission explicitly allow it | Improvement on independent evaluation, both directions where applicable, no class collapse | Source gate fails, B→A or rare classes regress, or use of whole evaluation batch violates per-file inference rule |

### 8.3 Recommended order

1. First close physical signal validity and cohort integrity: Q40, service masks, timestamp gaps, duplicate semantics, ADC channel support, Pack rosters.
2. Then establish the strict single-source baseline and the non-strict both-sensor Source-augmentation baseline as **two separately frozen regimes**. Do not treat M34 as a strict baseline.
3. Test only one Q40-compliant representation hypothesis and one model intervention at a time. Avoid architecture sweeps.
4. Add per-sensor normalization and sensor-balanced batching only as controlled factors in the non-strict branch, because their present strongest evidence is M34 Pack_4.
5. Only after Source gates and H2, perform one frozen independent evaluation. Keep target calibration, target-specific PDS and UDA separate from strict zero-shot.
6. Decide whether 0.90 is feasible from independent results; do not extrapolate it from M34.

### 8.4 What would make 0.90 scientifically plausible

A result near 0.90 would require evidence that the present failure is largely caused by fixable measurement/label/transfer defects, not that the existing representation already separates all seven classes robustly. The evidence currently shows:

- a substantial same-vs-cross transfer penalty in EXP-026;
- low same-sensor matched performance on that particular comparison;
- repeated Source-CV gains that did not improve the reused historical Target holdout;
- Pack-dependent preprocessing and model rankings;
- class and direction collapse in selected runs;
- unresolved physical chemical and sensor identity.

Therefore the first plausible path is not a deeper network. It is a Q40-valid, physically comparable measurement representation; an authoritative label/hardware map; robust Pack-local class learning; and a separately evaluated transfer/calibration mode. If a valid same-sensor, Q40-compliant baseline remains far below 0.90, then sensor adaptation alone cannot close the gap: the team must investigate class ambiguity, label/chemistry variation, acquisition reproducibility and whether the current features contain enough discriminative information.

---

## 9. Experiment permissions matrix

| Activity | Current status | Reason |
|---|---|---|
| Read existing docs/reports and static source audit | ALLOWED | Decision-oriented, read-only |
| Draft organizer questions and preregistration design | ALLOWED | Does not access Target or fit parameters |
| Review existing aggregate Source reports | ALLOWED | Reuse-first policy |
| Open new real Source raw CSV/cache/predictions | NOT AUTHORIZED by this task | Requires W0036 gate review and specific owner approval |
| New Source feature build/cache rebuild | FORBIDDEN NOW | Q40/H1 and experiment authorization incomplete |
| New Source OOF/training/model fitting | FORBIDDEN NOW | W0036 eight gates not passed and H3/H4 incomplete |
| Hyperparameter/model selection on existing reused Target holdout | FORBIDDEN | It is not independent and has prior repeated use |
| Target raw/features/labels/statistics/inference/calibration/UDA | FORBIDDEN | User explicitly embargoed Target; H2 not passed |
| Production preprocessing / classifier change | FORBIDDEN NOW | No confirming Q40 real-data experiment and no production promotion |
| M9.4 tested one-analyte correction family | CLOSED NO-GO | No robust gain under tested protocol |
| M11 tested cross-Pack PDS | CLOSED NO-GO | Worse than baseline and shuffled-pair control |
| Target-specific PDS | NOT TESTED; NOT AUTHORIZED | Separate calibration permissions unresolved |
| MMD/InfoNCE synthetic implementation | SYNTHETIC ONLY | No real-data performance evidence |
| Full architecture sweep | FORBIDDEN | No falsifiable, registered decision question |

---

## 10. Ordered blocker-closure plan

| Priority | Action | Evidence required to close | Output / stop condition |
|---:|---|---|---|
| 1 | Reconcile/register the real Q40 evidence package against the completed implementation | Locate exact annotation manifests, real raw-file/Timestamp bindings, independent reviews or resolved adjudication, governance evidence and Pack × A/B coverage; do not rebuild Q40 code | If package exists, audit and bind it; if components are absent, list only those gaps. H1 stays OPEN until evidence is verified |
| 2 | Validate Q40 masks on real Source files across Pack × A/B | Every valid V-sweep and service interval accounted; below-200 positions retained; service excluded from all modalities; ambiguous intervals fail closed | Publish counts, examples, masks, digest audit and failures; no model fit in this stage |
| 3 | Resolve physical experiment/sensor/phase mapping | Organizer hardware crosswalk and p1/p2/p3 semantics | Keep physical identity UNKNOWN until received |
| 4 | Reconcile source rosters and row semantics | Exact Pack-specific paired IDs; duplicate conflict adjudication; cadence/gap and ADC policy | Freeze cohort hashes only after resolution |
| 5 | Resolve official metric/calibration rules and H2 path | BA1/BA2 example, exact option scores/calibration roster, independent evaluation cohort and explicit access role | No Target access before separate owner approval |
| 6 | Freeze H3 preregistration and H4 budget | Immutable cohort/fold/seed/config hashes; primary and secondary metrics; CI; failure/GO/STOP; compute cap | W0036 review of all eight gates; if any open, no training |
| 7 | Execute one Source-only candidate/control comparison | Explicit owner authorization for that exact protocol; Q40 pipeline; source-only inputs; checkpoint/resume | Stop on failed smoke, invalid support, missing class, cap breach or preregistered NO-GO |
| 8 | One independent evaluation of a frozen candidate | H2 and separate owner authorization | No iterative retuning after final evaluation |

---

## 11. W0036 gate review

| W0036 gate | Required proof | Current status |
|---|---|---|
| 1. Decision question | Result changes a concrete model/data decision | PARTIAL — future candidate question is defined, but no single final candidate approved |
| 2. Falsifiable mechanism | Physical/statistical cause and predicted intervention effect | PARTIAL — cadence/support and domain mismatch are supported; Q40 event truth not proven |
| 3. Novelty / prior evidence | Existing code/reports checked; no repeated run | PARTIAL — substantial historical evidence reviewed; new Q40 real validation still missing |
| 4. Protocol eligibility | Q40, classes, calibration, organizer permission | BLOCKED — real Q40 annotation/evaluation and physical mapping remain open |
| 5. Independent validation | Folds and genuinely independent final evaluation source | BLOCKED — local Target holdout reused; H2 absent |
| 6. Preregistered GO/NO-GO | Cohort, folds, seeds, uncertainty, failure handling and thresholds frozen | BLOCKED — W0086 template is not frozen |
| 7. Resource budget | Measured, owner-approved cap and stop rule | BLOCKED — historical runtimes exist; cap not approved |
| 8. KPI relevance | Credible link to official BA1/BA2 and independent Target | BLOCKED — R1/H2 unresolved; Source BACC is not Target progress |

**W0036 result: NOT PASSED.** No new real-data experiment may start.

---

## 12. Final readiness decision

**НЕЛЬЗЯ НАЧИНАТЬ ОБУЧЕНИЕ**

This decision follows from the actual blockers, not from a preference to delay:

- Q40 engineering implementation is complete. The separate H1 real-evidence package (real annotation manifests, review/adjudication records, governance and cross-Pack × A/B evidence) is not present/verified in the reviewed repository artifacts.
- H2 independent authorized Target evaluation is absent, and Target is explicitly embargoed.
- H3 preregistration is a draft with unresolved cohort, metric aggregation, uncertainty and failure rules.
- H4 compute cap is not approved.
- R1 official scoring/calibration aggregation is incomplete.
- R2 physical sensor/chip/channel mapping is unknown.
- W0036's eight gates are not all passed.
- The strongest current results are either Source-only diagnostics or a reused historical Target holdout; none is a valid independent official score.

### Exact next technical action

Prepare the real Q40 annotation package and hardware/cohort crosswalk request using the narrow questions in Section 5. Until that evidence is received, independently reviewed and reconciled, keep Target closed and do not start a new real-data build, training, inference or calibration.

---

## 13. Audit verification record

- Read-only repository and documentation review completed.
- M43 and W0092 evidence reconciled; M22, M27–M34, M40–M42, M9.4 and M11 conclusions carried forward with their protocol qualifications.
- H1/H2/H3/H4/R1/R2 statuses documented.
- Q40 evidence matrix and physical identity register prepared.
- Organizer follow-up questions narrowed to unanswered project-scoped issues; answered Q40 semantics, BME fallback, seven-class scope and one-Pack evaluation details are not repeated.
- No Target access; no raw data/cache inspection; no training/inference/calibration; no tests; no preprocessing or production changes.
- No mutating Git operation or existing artifact mutation; only read-only Git status/ref queries were used.
- New document: docs/NEXT_TRAINING_READINESS_2026-12-29.md.
