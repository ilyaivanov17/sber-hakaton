# EXP-014 research summary — M9–M12

**Дата среза:** 22.12.2026  
**Рабочая ветка:** `exp014-domain-shift`  
**PR:** #3, Draft → `main`  
**Статус:** research-only; production preprocessing, M0, submission inference и основной strict zero-shot pipeline не менялись.

Документ фиксирует агрегированные результаты локальных экспериментов, опубликованные в репозитории. Полные M12 кэши, checkpoints и sample-level audit не публикуются. Метрики ниже относятся к исходным исследовательским прогонам до M12 hardening rerun.

## 1. M9 — protocol, leakage and adaptation audits

- Metadata-only baseline: около случайного уровня (`0.14–0.15` для 7 классов); сильного metadata-only shortcut не обнаружено.
- В проверенных артефактах не обнаружены exact-content duplicate groups и пересечения sample IDs между source/target split; fuzzy physical-sample identity отдельно не доказана.
- Date/class association слабая: Cramér's V `0.072–0.149`.
- M9.2: 70 unlabeled target rows per Pack для calibration pool; средний BACC M0 `0.2029`, M2 calibration-only `0.1909`, CORAL `0.1707`, DANN `0.2273`. DANN имел class collapse и ухудшения B→A; не принят в production.
- M9.3: LODO K=5/10 feasible в `12/12` folds, K=20 — `11/12`; Pack_2 имеет только две даты и низкую temporal power.
- M9.4: fixed z-score/bias/affine/latent corrections не дали устойчивого эффекта; one-analyte correction закрыт как NO-GO в проверенной постановке.
- M6 few-shot остаётся отдельно маркированным supervised non-strict режимом.

## 2. M10 — physics-aware features

- Построено 255 признаков на основе `logR = -log(G)`, `delta_analyte = logR_analyte - logR_pre`, `delta_post = logR_post - logR_pre`, температурных response, hysteresis, channel interactions и masks.
- Same-sensor date-grouped OOF: shrinkage LDA `0.5901`, Linear L2 `0.5783`, compact MLP `0.5669`; M7 reference `0.4705`.
- Full strict cross-sensor M10 LDA: `0.2399` против M0 `0.2581`.
- R1/R2-only M10: `0.2704`, но Air recall `0.413` против `0.819` у M0. Это class trade-off, не универсальная замена M0.
- Verdict: stronger within-sensor separability, but unresolved sensor domain shift. M10 — research expert, не production default.

## 3. M11 — cross-Pack PDS

- Best tested mean BACC `0.1541`; tested range `0.1385–0.1541`.
- M10 R1/R2 baseline `0.2704`; shuffled-pair negative control `0.1520`.
- `0/24` contexts improved; Air/A5 were strongly degraded.
- Verdict: NO-GO for the tested configuration. Не повторять без новой физической гипотезы.

## 4. M12 — heterogeneous ensemble

- Seed 42; common cohort: `5,154` samples across 8 Pack×direction contexts; M7 repeat-0 determines evaluation IDs, M0/M10 restricted by sample_id.
- Single expert means: M0 `0.2577`, M7 `0.2123`, M10 `0.2701`.
- Equal-weight M0+M10 soft voting: `0.2832` (+`0.0255` vs common-cohort M0), improved `7/8` contexts, but mean A5 recall fell by `0.060` and Air by `0.042`; it does not meet the +0.03 gain / class-preservation GO criteria.
- All-three hard voting: `0.2745` (+`0.0168`), also below the GO gain threshold.
- M7 probabilities/checkpoints were not saved; one-hot fallback is diagnostic only and must not be described as calibrated probabilities.
- No ensemble passes GO; M0 remains default. No production changes.

### Oracle scope

Reported oracle BACC `0.505` / accuracy `0.520` chooses a correct expert hard argmax whenever one exists. It is an upper bound only for a selector restricted to the existing hard predictions; it is **not** an upper bound for soft probability fusion. The `46.2%` all-three-hard-experts-wrong rate applies only to the saved hard predictions.

### Calibration scope

The original `source_oof_*_cal` metrics used the same complete source OOF scores to fit and evaluate the final temperature. They are apparent/post-fit values, not independent validation. Target reliability is diagnostic only. An independent source calibration assessment requires outer held-date evaluation, with the temperature itself fitted on inner dates excluding the outer date.

### Hardening status

M12 hardening has been prepared and its synthetic focused tests pass `14/14` in an isolated review environment. These are not Windows user-run results. The deterministic full M12 rerun on real local caches/checkpoints has **not** been run after hardening. Planned guards include duplicate-safe sample ID indexing, complete M7→M0/M10 cohort coverage, exact-once date OOF coverage, per-fold 7-class support, probability matrix validation, nested date-held-out calibration and a local-only sample-level audit file. Do not publish `m12_sample_audit_LOCAL_ONLY.csv`.

## 5. Production and repository policy

- M0 remains the primary strict zero-shot baseline.
- M6, M2/M3/UDA and other adaptation results must remain separate from strict zero-shot.
- M9–M12 do not change production preprocessing, model weights, checkpoint inference or P8 default.
- Raw measurements, feature caches, checkpoints and sample-level prediction/audit CSVs remain local.
- PR #3 is Draft. The branch must be reconciled with current `main` before merge; no direct main updates are intended.

## 6. Next actions

1. Complete M12 hardening and verify on the user's Windows clean Python environment.
2. Run deterministic M12 inference/audit from existing seed-42 checkpoints and feature caches; do not retrain M0/M7/M10 or rerun M10/M11.
3. Review OOF coverage, nested calibration status and sample-level local audit.
4. Reconcile `exp014-domain-shift` with current `main` using an explicit non-destructive integration plan.
