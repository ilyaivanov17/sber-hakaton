# W0081 — Source-data readiness static audit (28.12.2026)

**Status:** STATIC AUDIT COMPLETE; **NOT READY FOR REAL SOURCE-ONLY TRAINING**. No real CSV, raw measurement, annotation, cache, Target label or Target feature was opened; no training/OOF/inference/calibration/BACC was run.
**Basis:** current code/tests/configs/contracts plus W0036/W0073–W0079 and prior aggregate evidence. This is not proof of real-data correctness.

## 1. Future Source-only pipeline architecture (target contract)

```
metadata (measurement/fold manifests; Pack-local, no Target)
        │
        ▼
SourceTrainPlan (Pack-local 7 classes, date/group folds, no Target IDs)
        │
        ▼
one authorized raw Source file task (Pack/measurement/sensor/raw path)
        │
        ▼
Q40 annotation package: two independent reviews or resolved adjudication
+ external governance reference + peak/trough/next-peak extrema + service mask
        │
        ▼
W0078 aggregate attestation (Q40_ANNOTATION_CONSISTENT; target_feature_eligible=False)
        │
        ▼
Q40-aware Phase-Residual builder (apply Q40 masks before filtering/interpolation;
maps raw eligible samples/grid aliases; produces typed tensors + mask mapping weights)
        │
        ▼
W0079 provenance binding (raw SHA, Timestamp axes, aggregate digest, config digest,
source + grid masks, selected sweeps, tensor digests; reject unprovenanced legacy results)
        │
        ▼
Phase-Residual trainer (accepts only provenance-bound typed Source TRAIN; fits normalizer
and class weights on Source TRAIN only; Source-inner validation; fixed seeds/folds)
        │
        ▼
one frozen candidate; independent authorized evaluation path (not the reused local holdout)
```

Production M0/PT-004/P8 are **not** this pipeline and remain unchanged.

## 2. Ready contracts

| Contract | Status | Evidence |
|---|---|---|
| Pack-local class ontology in Source plans | READY | `src/torch_native/source_plan.py`: `SourceTrainPlan` requires `Pack::` labels and exact seven Pack classes; `pack_class_order` |
| Source/Target separation at batch load | READY | `src/torch_native/dataset.py`: `load_source_train_batch`, `load_target_test_batch`; Target batch has no labels; metadata-only readers in `target_eval.py` |
| Target labels only after prediction hash | READY | `target_eval.read_eval_labels_posthash`; `tests/torch_native/test_target_label_access.py` |
| Q40 per-leg/V-sweep/mask primitives | READY (synthetic) | `q40_protocol.py`, `q40_eligibility.py`; W0074 synthetic tests |
| Annotation review/adjudication/JSON schemas | READY (synthetic) | `q40_annotation_review.py`, `configs/q40_annotation_manifest.schema.json`, `configs/q40_adjudication_record.schema.json`; W0049 tests |
| Aggregate Q40 attestation | READY (synthetic; H1 open) | W0078 `q40_attestation.py`; 28 synthetic tests; H1 real evidence open |
| Provenance binding Q40 ↔ builder output | READY (synthetic; bounded mapping) | W0079 `phase_residual_provenance.py`; 14 adversarial synthetic tests; legacy unprovenanced result rejected |
| Phase-Residual representation/training adapter | READY (isolated) | `phase_residual.py`, `phase_residual_training.py`, normalizer; tests |
| Stage-3 CORAL/MMD/DANN/paired contrastive adapters | READY (synthetic only) | `phase_residual_adaptation.py`; 6 tests; no real target/training |
| Sparse few-shot/ensemble/release tooling | READY (legacy/synthetic) | W0063/W0064/W0065/W0068/W0069/W0071/W0072; no winning model, no real selection |
| Calibration/evaluation split | READY (tests; not run on real) | `adaptation_protocol.select_calibration_pool`, `deployment` roster checks; `test_p7_adaptation_protocol.py`, `test_deployment.py` |
| Existing PT-005 Source cohorts/folds (research template) | PARTIAL | EXP-025/026 registered Source-only protocol; local counts below; not a finalized future cohort |
| Python 3.12 local verification | PARTIAL | W0080: clean venv Python 3.12.1/torch 2.16.0+cpu/NumPy 2.5.5; 128 tests PASS; clean install/CI rerun pending |

## 3. Unverified contracts and defects found

### 3.1 Q40 real evidence (blocking)
- No real timestamp-bounded positive/negative Q40 annotations, independent reviews, adjudicated cases, real governance registry/authority, or cross-Pack/both-sensor validation exists. W0078/W0079 are synthetic-only; H1 remains OPEN.
- `q40_attestation` cannot authenticate people/registry; governance is a structural reference.
- W0079 grid mapping is an **envelope** binding (`selected_sweep_temperature_envelope_v1`), not exact per-grid interpolation-weight mapping; legacy PT-005 builder filters/interpolates and does not expose interpolation weights.

### 3.2 Legacy builder is not Q40-aware (blocking for real Phase-Residual)
- `phase_residual_builder.py` uses PT-005 `select_paired_vcycle_bounds` and `_build_phase_curve`; its selected heating sweeps can include a 390 °C plateau (verified with a synthetic probe), and it does not apply Q40 masks before filtering/interpolation.
- W0079's positive synthetic fixture used a simplified strictly monotonic V-cycle; a legacy result whose selected sweep includes Q40-ineligible samples is rejected. Therefore **the current legacy PT-005 builder must not be used as the Q40-compliant training builder**; a Q40-aware builder applying W0078 masks + grid-alias weights is still required. W0079 does not fake this guarantee.
- The W0079 binder currently produces a separate typed provenance result; it is not yet a mandatory argument to `phase_residual_training`/`phase_residual_inference`.

### 3.3 Trainer/inference accept naked tensors (defect)
- `phase_residual_training.train_phase_residual_model(...)` accepts phase-residual tensors directly; it does not require `Q40ProvenanceBoundPhaseResidualSample` / provenance digest.
- `phase_residual_inference.py` can consume a checkpoint + naked phase tensors; Q40 provenance/eligibility is not enforced at the deployment boundary.
- `phase_residual_adaptation` accepts source/target-calibration tensors without bound Source cohort/fold/calibration-ID manifest; it is synthetic research tooling only.
- Required fix before any real training: trainer and inference APIs must accept only a typed provenance-bound eligible sample/dataset (or a validated dataset object carrying per-sample provenance), rejecting unprovenanced/legacy PT-005 inputs. W0079/W0078 modules are the building blocks; integration is not done.

### 3.4 Legacy pooled-label code remains (must not be reused)
- `scripts/run_m13_multipack_source_training.py::load_pooled_source/stack_batches` strips `Pack::` and pools Analytes across Packs. This is the historical M13/M18/M20/M22 path; Q58 makes it invalid for a global chemical ontology.
- Future Source training must use `source_plan.py` Pack-local plans and pack-scoped labels. Do not pass legacy pooled batches into the future pipeline.

### 3.5 Cohort/fold/roster gaps
- Local EXP-025/026 working cohorts: Pack_1 793/793, Pack_2 415/411, Pack_3 1,025/1,025, Pack_4 635/634 (A→B/B→A; EXP-028 reconciliation). Pack_3 local 1,025 IDs vs organizer-confirmed 1,024 official core; exact omitted ID unknown; do not infer it.
- 12 Pack×date folds (P1 3, P2 2, P3 4, P4 3); 2 directions × 3 seeds. These are a research template, not a frozen final preregistration.
- No final cohort membership list, uncertainty estimator, compute cap, or frozen Source GO/STOP thresholds for the future candidate.

### 3.6 Official evaluation / Target boundary
- W0075: official evaluation input is one Pack; do not use cross-Pack synchronized pairs/statistics in that path absent written approval. `deployment`/`inference_pipeline` enforce same-Pack fusion and explicit sensor; a complete one-Pack official adapter/calibration protocol is not finalized.
- Reused local Target holdout is not an independent test and must not select new candidates.
- Official score aggregation, exact calibration count/content, and separate mode score reporting remain unresolved; no official Target evaluation path exists for a final KPI claim.

### 3.7 Physical/hardware mapping
- Experiment→sensor A/B, physical p1/p2/p3 aliases and cross-Pack chemical crosswalk are not proven. Paths use manifest `file_A`/`file_B` and sensor A/B metadata; do not invent physical chip identity.

### 3.8 Environment/reproducibility
- W0080: base `py -3.12` is Python 3.12.1 x64 but lacks torch; clean P5 venv is 3.12.1/torch 2.16.0+cpu/NumPy 2.5.5; CI lock pins NumPy 2.5.4. CI changed to `python-version: "3.12.1"` but not rerun; clean install/full suite pending.
- Clean P5 venv lacks pandas/scipy/scikit-learn/pytest; focused 128 tests passed there.

## 4. Leakage/data-flow matrix

| Data flow | Required rule | Current control | Status |
|---|---|---|---|
| Target labels → source fit/normalizer/class weights | Never | `dataset.load_target_test_batch` has no labels; post-hash reader only | READY |
| Target features → normalizer/transform fit | Not in strict zero-shot | Source-TRAIN normalizer in `phase_residual_training`/`normalization`; no target fit | READY (not run real) |
| Target batch stats / alignment | Only separate M2/calibration modes; never strict zero-shot | `adaptation_protocol` calibration-only stats; no real run | READY design; BLOCKED real |
| Calibration IDs ↔ evaluation IDs | Exact disjointness/complement | `select_calibration_pool`, `deployment` roster checks, tests | READY (synthetic/tests) |
| Target/eval IDs in SourceTrainPlan | Forbidden | `source_plan` built from Source measurement/fold manifests; no target IDs | READY |
| Cross-Pack Analyte pooling | Forbidden without crosswalk | `source_plan` Pack-scoped; legacy M13 violated | Future READY; legacy code must be avoided |
| Raw/source vs target sensor file | Only selected sensor; no opposite-sensor leakage in strict path | `dataset` sensor-specific loads; target batch label-free | READY |
| Pair/synchronized IDs | Only verified pair manifests; never inferred from order | W0062 pair-ID set equality; no authoritative pair loader | PARTIAL; not run |
| Q40 masks/annotations | Reviewed/attested; target eligibility only after policy | W0078 synthetic; `target_feature_eligible=False`; legacy builder Q40_UNVERIFIED | BLOCKED real |
| Reused Target holdout | Not for iterative selection; not independent | historical M18/M20/M22 references; no new Target run | BLOCKED for new selection |
| BME missing/all-zero fallback | No zero-as-real; optional fallback | M18 research/fallback; PT-005/PhaseResidual BME not integrated | PARTIAL |
| Production defaults | M0/PT-004/P8 unchanged | No production edits in W0078/W0079/W0081 | READY |

## 5. Pack × direction matrix (Source research template; no new run)

| Pack | A→B local IDs | B→A local IDs | Date folds | Seeds | Future run status |
|---|---:|---:|---:|---:|---|
| Pack_1 | 793 | 793 | 3 | 42/43/44 | NOT RUN; candidate not frozen |
| Pack_2 | 415 | 411 | 2 | 42/43/44 | NOT RUN; 4-record asymmetry |
| Pack_3 | 1,025 | 1,025 | 4 | 42/43/44 | NOT RUN; local cohort ≠ confirmed 1,024 official core |
| Pack_4 | 635 | 634 | 3 | 42/43/44 | NOT RUN; 1-record asymmetry; support loss |

- Total: 12 folds × 2 directions × 3 seeds = 72 Source fits per candidate/control (template).
- All classes are Pack-local; Candidate/control must use identical cohorts, folds, seeds, masks, and metric code. No BACC is claimed for the future candidate.
- EXP-025/026 are historical Source research; not Target scores.

## 6. User checklist readiness matrix

### Этап A — температурный пик / V-sweep / Q40
| Item | Status | Evidence / gap |
|---|---|---|
| Поиск температурного пика | PARTIAL | W0074/W0078 require caller-supplied peak→minimum→next-peak; no independent peak detector; real validation missing |
| Охлаждение и нагрев | PARTIAL | W0048 `validate_q40_leg`, W0078/W0079 synthetic; real sweeps not validated |
| Исключение подцикла 390→295 °C | PARTIAL | service-zone mask + annotation semantics; no real detector/proof |
| Исключение выдержки около 300 °C | PARTIAL | same; synthetic service tests only |
| Исключение газообменных переходов | PARTIAL | annotation/service-mask requirement; no automatic gas-event detector; real annotations absent |
| Три сегмента purge/analyte/air | DONE (contract/synthetic) | W0074/W0078; exactly three phases; legacy PT-005 has three |
| Температуры ниже 200 °C | DONE (synthetic) | W0074/W0078 tests include below-200; no 200 cutoff |
| Пропуски и ADC sentinel | PARTIAL | channel-level masking/protocol; real ADC validation absent; W0078 ADC test synthetic |

### Этап B — Source/Target boundary
| Item | Status | Evidence / gap |
|---|---|---|
| A→B и B→A во всех четырёх Pack | PARTIAL | EXP-025/026 contracts; no real training; candidate not frozen |
| Pack-local Analyte | PARTIAL | `source_plan` enforces; legacy M13 pooling remains and must not be used |
| Идентификация сенсора по experiment ID | PARTIAL / BLOCKED | manifest `file_A`/`file_B` and sensor metadata exist; physical A/B + p1/p2/p3 mapping unconfirmed |
| Независимая обработка каждого Target-файла | PARTIAL | `dataset.load_target_test_batch` file/ID-level; official one-Pack adapter not final |
| Отсутствие общих Target statistics | DONE (contract/tests) | strict zero-shot APIs; M2 separate; no real target run |
| Zero-shot и calibration | DONE (design/tests) | adaptation protocol; separate modes; not run |
| Исключение calibration measurements из BA | PARTIAL | disjointness/complement checks/tests; calibration counts/mode unresolved; no real run |

### Этап C — оценка и отчётность
| Item | Status | Evidence / gap |
|---|---|---|
| Пять синхронных пар | UNKNOWN / BLOCKED | organizers call five a good amount; exact count/protocol not fixed; no authorized pair manifest |
| Результаты по Pack | NOT DONE | no new run; historical M18/M20/M22 only |
| Результаты по направлениям | NOT DONE | no new run; A→B/B→A separate elsewhere |
| Среднее и разброс | PARTIAL (infra) / NOT DONE new | metrics + seed aggregation exists; no new cohort result |
| Precision, recall, confusion matrix | DONE (metric code); historical only | `metrics.py`, target/historical reports; no new candidate |
| Устойчивость к отсутствующим BME688 и каналам | PARTIAL | W0078 synthetic ADC/BME; M18 fallback historical; no real PT-005/PhaseResidual |
| Качество относительно стоимости калибровки | NOT DONE | no calibration budget/real few-shot evaluation |

### Этап D — финализация/сдача
| Item | Status | Evidence / gap |
|---|---|---|
| Чистая установка | PARTIAL | W0080 clean P5 venv verified; clean install from requirements not run |
| Версии Python и библиотек | PARTIAL | Python 3.12.1/torch 2.16.0+cpu; NumPy 2.5.4 CI vs 2.5.5 P5; CI not rerun |
| Обученные веса | BLOCKED | no real training authorized; no new production checkpoints |
| README | PARTIAL | W0080 added explicit Python 3.12 commands/environment note; full final instructions pending |
| Полный отчёт | NOT DONE | final candidate/evaluation absent |
| PDF 1–3 слайда | NOT DONE | not produced |
| Расширенная презентация | NOT DONE | not produced |
| Публичный репозиторий | PARTIAL | PR #8/#9 history; current branch has extensive uncommitted work; no commit/push in this iteration |
| Комплект сдачи и сроки | BLOCKED / UNKNOWN | official protocol/dates/score not finalized; no submission package |

## 7. Missing preregistration parameters

| Parameter | Status | Comment |
|---|---|---|
| Exact Source cohort IDs and roster | UNKNOWN / BLOCKED | local P3 1,025 vs official 1,024; final list absent |
| Outer folds/date grouping | PROJECT PROPOSAL | 12 Pack×date folds from EXP-025/026 template; not frozen for future candidate |
| Directions | CONFIRMED (A→B, B→A separate) | project/official requirement |
| Seeds | PROJECT PROPOSAL | 42/43/44 template |
| Candidate/control equality | CONFIRMED requirement | identical cohort/folds/seeds/masks/metrics |
| Metrics | CONFIRMED/PROJECT | BACC, macro-F1, per-class recall, confusion, Pack×direction; uncertainty estimator UNKNOWN |
| Source GO/STOP thresholds | PROJECT PROPOSAL | W0052 draft +0.03 etc.; not official/frozen |
| Compute budget | UNKNOWN / BLOCKED | W0036; no measured cap |
| Calibration budget/selection | UNKNOWN | exact k/analyte/air count not fixed |
| Target evaluation interface/cohort | BLOCKED | independent authorized path absent; reused holdout not valid |
| Official BA aggregation/score modes | UNKNOWN | Q43/Q55/Q57 unresolved; W0075 one-Pack |
| Q40 real annotations/governance | BLOCKED | H1 evidence absent |
| Physical A/B and chemical crosswalk | UNKNOWN | Q58/Q75; do not invent |
| Uncertainty/failure policy | UNKNOWN | preregistration freeze incomplete |

## 8. Blockers to real training, in order

1. **Owner authorization** for a bounded W0036 experiment (cohort, questions, compute cap, stop rules); no override is implied by W0079–W0081.
2. **Real Q40 evidence**: timestamp-bound annotations, two independent reviewers, adjudication, governance registry/authority, cross-Pack/both-sensor validation; H1 not closed.
3. **Q40-aware builder + exact grid mapping**: apply Q40 masks before filtering/interpolation; emit per-grid mask/alias provenance; legacy PT-005 builder's plateau/interpolation limitation must be resolved.
4. **Mandatory provenance in training/inference**: trainers/inference accept only typed provenance-bound Source samples; reject legacy/unprovenanced tensors; dataset-level provenance validation.
5. **Frozen future cohort/folds/seeds/uncertainty/GO-STOP/compute budget** and clean preregistration.
6. **Independent authorized Target evaluation path** (not reused holdout), official one-Pack/calibration mode, score aggregation.
7. **Clean Python 3.12.1 install + CI rerun**, resolve NumPy 2.5.4/2.5.5 pin.
8. **Physical A/B/p1-p2-p3 mapping/crosswalk** (or explicit Pack-local scope that does not require them) and documented limits.

## 9. What exactly is needed before safe real Source-only training (after owner permission)

- A bounded owner-approved protocol naming exact cohort, folds, seeds, candidate/control, metrics, guardrails, compute budget and stop conditions.
- A complete real Q40 annotation/governance package producing valid aggregate attestations, plus a Q40-aware builder and provenance-bound dataset; no legacy PT-005 or naked tensors.
- Integration tests proving trainer/inference reject missing/wrong provenance, wrong Pack/sensor, wrong config, Q40_UNVERIFIED and target/eval contamination.
- A clean Python 3.12.1 environment from pinned requirements with CI/full tests PASS; no unresolved NumPy/CI divergence.
- A frozen Source GO/STOP gate and a separated evaluation plan; **target labels/Target scoring are not required for Source-only training**, but any KPI claim requires the separate independent Target path.
- Until all of these exist, W0036 remains active and the project must not start real Source-only training or claim a new BACC.

## 10. Static-audit scope

Only code/configs/tests/docs were inspected. No raw CSV, raw traces, feature caches, real annotations, Target features/labels, checkpoints or sample-level predictions were opened; no training/OOF/inference/calibration/BACC/compute pilot was run. No production defaults, M0/PT-004/P5 artifacts or historical results were changed.
