# M20 — Sample-wise residual humidity gating

**Date:** 2026-12-25
**Stage:** P4/P5 research candidate; strict zero-shot; production unchanged
**Status:** COMPLETE — Source GO; Target Research NO-GO; Production GO = false

## Motivation

M18 established a reproducible research improvement over M13: nested Source CV BACC 0.587424 and target BACC 0.406282. M19 then tested reduced humidity representations. Delta-only and absolute-H controls did not meet the predeclared source gate, so the complete 14-feature M18 humidity representation remains the supported feature contract.

M20 tests one architectural change, without changing features or preprocessing: a learned per-sample gate regulates how much the humidity embedding is added to the MOX embedding. The gate is conditioned on both embeddings, and all learned parameters are fitted on source data only.

## Model

- MOX encoder: unchanged M13 mask-aware 7000 → 128 → 64.
- Humidity encoder: unchanged M18 14 → 32 → 16.
- Humidity projection: 16 → 64.
- Scalar sample gate: sigmoid(Linear(concat(MOX_64, humidity_16), 1)); zero-initialized weights and bias -1.
- Fusion: MOX_64 + gate(sample) × projected_humidity_64.
- Classifier: 64 → 7.

The gate starts at approximately 0.268941 for every sample, then can learn sample-dependent values. No new environmental modality, phase heuristic, target-side adaptation or ensemble is introduced.

## Evaluation protocol

Use the full M18 14-feature humidity CSV and schema unchanged. Source-only nested CV must use the exact nested_pack_date_grouped_3fold_v1 outer/inner group assignments and seeds used by M13/M18. MOX normalizer and humidity scaler are fitted independently within each source TRAIN partition; the outer TEST is scored once.

The outer H-signal gate is computed from available/reliable H rows in outer TRAIN only. If it fails, that fold reuses the matching M13 prediction and does not fit M20. M20 source metrics are compared with the matched M18 and M13 source-CV rows.

## Predeclared source gate

Proceed to any target-stage work only if:
- 72/72 outer metric rows are complete, unique and split/prediction-ID aligned with M13 and M18.
- At least 6/12 H-signal gates pass in each direction.
- Mean Source CV BACC is at least 0.577424 (M18 minus 0.01).
- Mean macro-F1 is at least 0.547488 (M18 minus 0.01).
- No mean class recall is more than 0.05 below M18.
- At least 5 of 8 Pack × direction contexts are no worse than M18 by more than 0.01 BACC.
- No outer TEST metric is used for model selection.

If any source gate fails, M20 stops as NO-GO. No M20 final checkpoints are trained, no target inference is run, and no target labels are read.

## Target-stage criteria (only if the source gate passes)

Target-stage evaluation will be predeclared against M18. Research GO requires mean BACC gain of at least 0.02, positive gains in at least 5/8 Pack × direction contexts, at least 3/4 Packs, both directions, and at least 2/3 seeds; macro-F1 must not be below M18 and no mean class recall may drop by more than 0.05. This remains research-only; production M0/defaults stay unchanged.

## References

- M18 artifacts: artifacts/m18_optional_humidity_transfer_20261224_nested_cv/
- M19 artifacts: artifacts/m19_humidity_attribution_20261223/
- Config: configs/m20_residual_humidity_gating.json


## Фактические результаты M20 (25.12.2026)

**Статус: COMPLETE. Source GO; Target Research NO-GO; Production GO = false.** M20 завершён по заранее объявленному протоколу. Этот блок supersedes промежуточные записи о текущем исполнении M20.

### Гипотеза и архитектура

M20 сохранил без изменений M18 versioned 14-feature humidity input и M13 mask-aware MOX encoder. Единственное новое звено — sample-wise scalar residual gate:
- MOX: 7000 → 128 → 64;
- humidity: 14 → 32 → 16, затем projection 16 → 64;
- gate: sigmoid(Linear(concat(MOX_64, humidity_16), 1)), initial weights zero, bias −1;
- fusion: MOX_64 + gate(sample) × projected_humidity_64;
- head: 64 → 7.

Humidity CSV использован read-only и с тем же SHA-256, что M18: ca49401f26f41242bf5f70202af1e1fc41bdc0858f58993774f7a0bea3ea0422. Feature schema остаётся m18_humidity_feature_schema_v2_h_available_contract. Никакие target-side statistics, adaptation, few-shot calibration или новые environmental inputs не применялись.

### Nested Source CV — Source GO

Протокол nested_pack_date_grouped_3fold_v1, 72 outer runs (4 Pack × 3 даты × 2 направления × 3 seeds):
- M13: mean BACC 0.437603, macro-F1 0.397099.
- M18: mean BACC 0.587424, macro-F1 0.557488.
- M20: mean BACC 0.590809, macro-F1 0.561899.
- M20−M18: BACC +0.003385, macro-F1 +0.004411; M20−M13 BACC +0.153206.
- Направления: A→B 0.566641 vs M18 0.558538; B→A 0.614977 vs M18 0.616310. Прирост не одинаков по направлениям.
- Самое большое снижение mean class recall относительно M18 — 0.010542 (Analyte_3), ниже лимита 0.05.
- Все 8/8 Pack × direction контекстов не хуже M18 более чем на 0.01 BACC.
- H-signal gate: 12/12 folds в A→B и 12/12 в B→A; all-source eta² A→B 0.339464, B→A 0.393722 при threshold 0.01.

Заранее заданные source thresholds выполнены: mean BACC ≥0.577424; macro-F1 ≥0.547488; max mean class-recall drop ≤0.05; минимум 5/8 контекстов не хуже M18−0.01. Source gate = PASS.

### Независимая source integrity audit

- 72/72 run JSON; M13/M18/M20 — по 72 unique metric rows.
- 16,737 outer-test prediction keys на каждую модель; точный ID/key parity M13/M18/M20.
- 216 inner metrics; duplicate keys — 0; outer TEST нигде не использовался для выбора.
- Все 14 integrity checks — PASS; target data/labels на source этапе не использованы.

### M20 Final — Target Research NO-GO

После Source GO обучены 6 final source-only checkpoints (3 seeds × 2 направления). Target metrics получены в strict zero-shot режиме и сравнены с тем же M18 M0 reference:
- M13 target BACC 0.297723.
- M18 target BACC 0.406282, accuracy 0.404818, macro-F1 0.365621.
- M20 target BACC 0.404075, accuracy 0.403618, macro-F1 0.364652.
- M20−M18: BACC −0.002207, accuracy −0.001200, macro-F1 −0.000969; M20−M13 BACC +0.106352.
- Средний target class-recall drop максимален у Analyte_3: 0.025340, всё ещё ниже 0.05; Analyte_5 drop 0.022777. Но class-recall guard сам по себе не компенсирует отсутствие target BACC gain.

Pack × direction BACC deltas (M20−M18):
| Контекст | Δ BACC |
|---|---:|
| Pack_1 A→B | −0.020561 |
| Pack_1 B→A | −0.008331 |
| Pack_2 A→B | +0.039447 |
| Pack_2 B→A | +0.002026 |
| Pack_3 A→B | −0.010390 |
| Pack_3 B→A | −0.010425 |
| Pack_4 A→B | +0.002368 |
| Pack_4 B→A | −0.011792 |

Target research criteria не выполнены:
- средний BACC gain ≥0.02 — FAIL (факт −0.002207);
- положительные Pack × direction contexts ≥5/8 — FAIL (факт 3/8);
- положительные Packs ≥3/4 — FAIL (факт 1/4);
- улучшение в обоих направлениях — FAIL (A→B +0.002716; B→A −0.007130);
- macro-F1 не ниже M18 — FAIL;
- положительные seeds ≥2/3 — PASS (2/3);
- class recall drop ≤0.05 — PASS;
- fallback integrity — PASS.

Итог M20: Research NO-GO. Production GO = false. M20 не заменяет M18 и не меняет production M0. Target BACC 0.90 не достигнут; gap M20 до 0.90 — 0.495925.

### Target-label, hash, checkpoint и fallback integrity

- 6/6 checkpoint SHA-256 совпали; reloaded inference — 0 differing predictions.
- M13, M20 и M20 fallback prediction files имеют по 15,462 строк каждый; missing/extra/duplicate — 0.
- Все prediction files были записаны и SHA-256 сохранены до доступа к labels; затем загружено 5,154 target labels. Labels в prediction files отсутствуют.
- Prediction SHA-256: M13 a0d1ccbc26607785a495b63966daadd168f75fa9b4af627c83ed3e17698df872; M20 120393b529bf31ed3ceae560cebfda57af7ebefa3db9f9227d62ec1aeaef9698; M20 fallback e963fb5239ff53a83a1443be687205649be5b0f7815682ee0e7653b3be84d511.
- Fallback tests all_missing, all_zero, coverage_025, coverage_075: по 15,462 rows, 0 mismatches — PASS.
- Strict zero-shot: source-only fit; target features открыты после source fit; target labels после hashes; target statistics/adaptation/few-shot не использовались.

### Локальные проверки и файлы

- test_m20_residual_humidity.py: 6/6 passed.
- Real-data smoke: PASS, source A 2,730 samples, 7 classes, 64 inference rows; target не использовался.
- M13/M18 preflight: PASS; M20 source preflight: PASS; M20 Final preflight: PASS.
- py_compile и git diff --check — PASS.
- Финальный audit: artifacts/m20_residual_humidity_gating_20261225/audit_summary.json; target decision: go_no_go_decision.json; source gate: source_cv/source_gate.json; independent integrity audit: source_cv/m20_postrun_audit.json; hashes/leakage/fallback: evaluation/.
- Код, checkpoints, raw data, feature CSV/cache и sample-level predictions остаются локальными; в Git ничего не staged/committed/pushed. Production M0/preprocessing/P8 defaults не менялись.

### Вывод и единственный следующий шаг

Residual gate немного улучшил nested source CV, но не перенёс прирост на target. В финальном source refit средний train gate был высоким (A→B примерно 0.972–0.987; B→A примерно 0.840–0.846); это диагностическая подсказка о сильном использовании humidity residual, но не доказанная причина target NO-GO. Следующий шаг — узкая source/target post-hoc диагностика gate distributions и class errors, без подбора по target labels и без изменения M18/M0. Только после этой диагностики формулировать M21; широкий sweep не запускать.


## Post-hoc gate-output diagnostic

The target inference gate values were summarized after the fixed M20 predictions had been produced. This is descriptive only and was not used for training, selection, threshold changes or the GO/NO-GO decision.

| Pack | A→B mean gate | B→A mean gate | Humidity usable |
|---|---:|---:|---:|
| Pack_1 | 0.9908 | 0.6846 | 100% |
| Pack_2 | 0.9882 | 0.9922 | 100% |
| Pack_3 | 0.9965 | 0.6352 | 100% |
| Pack_4 | 0.9229 | 0.5483 | 100% |

Gate >0.95 frequency: A→B Pack_1/2/3/4 = 97.8% / 93.9% / 98.8% / 66.4%; B→A = 4.7% / 99.6% / 6.1% / 0.2%. The pronounced direction/Pack asymmetry is a candidate explanation for inconsistent target behavior, but it does not establish causality and does not change the NO-GO result.


## Post-hoc target error analysis (25.12.2026)

The frozen M18/M20 target predictions and M20 sample-gate outputs were compared post-hoc on the exact same 5,154 sample keys (15,462 seed-level rows). Hash/key integrity and metric reproduction passed. The M20 gate had near-zero sample-level Spearman association with relative correctness gain vs M18 (0.0404); class recall trade-offs were heterogeneous. This diagnostic does not change M20 Target Research NO-GO or Production GO=false. Full methods, hashes and tables: experiments/exp020_posthoc_target_error_analysis.md. No threshold tuning or training was performed.
