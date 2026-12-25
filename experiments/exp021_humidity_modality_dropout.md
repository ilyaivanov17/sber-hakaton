# M21 — Source-only humidity modality dropout

**Дата регистрации:** 25.12.2026
**Статус:** PRE-REGISTERED / NOT STARTED. Код, обучение и target inference ещё не запускались.
**Этап:** P6 research support; strict zero-shot. Production M0, preprocessing и P8 не меняются.

## 1. Вопрос и гипотеза

M20 сохранил полный M18 humidity branch и добавил обучаемый sample-wise residual gate. На source CV результат M20 лишь немного выше M18: BACC 0.590809 против 0.587424, macro-F1 0.561899 против 0.557488. Прирост на существующих inner validation folds (+0.008017 BACC) был больше, чем на outer source TEST (+0.003385); связь между парными inner/outer изменениями слабая (Spearman 0.2298). Inner metrics уже использовались для epoch selection, поэтому это descriptive evidence, а не независимый holdout.

В шести all-source **source-only** refit-моделях M20 gate рос от примерно 0.28–0.30 в epoch 1 до:
- A→B: 0.972192 / 0.987064 / 0.985971 на последней эпохе трёх seeds;
- B→A: 0.839765 / 0.846169 / 0.844500.

Эти значения получены на source training rows; они не являются validation/target измерениями и сами по себе не доказывают переобучение. Старые M20 inner-fold validation gate trajectories и inner sample predictions не были сохранены.

**Одна проверяемая гипотеза:** M20 может слишком сильно полагаться на humidity residual в процессе source fitting. Sample-wise dropout всей humidity modality с фиксированной вероятностью 0.20 может заставить MOX-путь сохранять классификационную информацию, оставляя humidity residual доступным при обычном inference.

Target class errors, target gate distributions и target labels **не используются** для этой гипотезы или выбора параметра. Вероятность 0.20 зафиксирована заранее: она совпадает с уже существующей hidden-layer dropout probability, не является результатом sweep.

## 2. Единственное вмешательство

M21 сохраняет M20 архитектуру, 14 M18 humidity features, MOX features, normalizers, class-weighted CE, AdamW, lr=0.001, wd=0.0001, batch size 128, hidden dropout 0.20, max 30 epochs, patience 6, seeds 42/43/44 и прежний nested split.

Изменяется только train-time modality regularization:
- Для каждого source sample генерируется один Bernoulli keep/drop mask с p(drop)=0.20.
- Один и тот же mask применяется ко всему humidity embedding [16] и projected residual [64]; это whole-modality dropout, а не независимый element/channel dropout.
- Для dropped sample gate получает нулевой humidity embedding, а humidity residual в fusion строго равен нулю.
- Для retained sample projected residual получает inverted-dropout scale 1/(1−0.20); gate получает не масштабированное retained embedding.
- В `eval()` и inference dropout выключен: доступна вся humidity modality. Input/output feature contract не меняется.

Не меняются preprocessing, M18 feature extraction, M13 MOX encoder, class weights, optimizer, data splits, target policy и production path.

## 3. Протокол source CV и выбор эпох

- `nested_pack_date_grouped_3fold_v1`: 4 Packs × 3 outer held-out dates × 2 направления × 3 seeds = 72 outer run/seed rows.
- Три inner group folds на каждый outer fold/seed: ожидается 216 inner metric rows.
- Группы outer/inner должны совпасть с уже сохранёнными M13/M18/M20 source-only split assignments; exact key and validation group parity — обязательный preflight.
- Normalizer и humidity scaler fit только на соответствующем source TRAIN.
- Для каждого inner fold best epoch выбирается только по inner-validation BACC с существующей patience=6 политикой. Для outer refit выбирается lower median трёх inner best epochs через существующую `select_refit_epoch`.
- Outer TEST не участвует в подборе эпох, гиперпараметров или параметров dropout. Outer metrics используются только один раз для заранее заданного source GO/NO-GO.
- Все 7 классов остаются в canonical order: air, Analyte_1…Analyte_6.

**Дополнительная запись, которой не было в M20:** для каждого inner fold сохранить validation predictions, gate values, per-class precision/recall/F1, 7×7 confusion matrix и per-epoch train/validation mean gate. Per-class outputs — диагностические; ими нельзя подстраивать M21 внутри этого же запуска.

## 4. Control и baseline

Повторно обучать M18/M20 не требуется: использовать уже завершённые и аудированные результаты на тех же split keys:
- M20 — главный source control и архитектурный базис.
- M18 — более сильный frozen target research reference.
- M13 — fallback для отсутствующей/ненадёжной humidity modality по существующему контракту.

Существующие baseline inputs проверяются по SHA-256 перед запуском. Если их хеши или split assignments отличаются от pre-registration, эксперимент остановить.

## 5. Заранее заданный source GO/NO-GO

Source stage проходит только при одновременном выполнении:
1. 72/72 уникальных outer run rows и exact prediction-key/true-class parity с M20; 216/216 уникальных inner rows и exact split/group parity.
2. Ни один outer TEST не использовался для выбора; все source-only leakage/integrity audits PASS.
3. H-signal gate проходит минимум на 6/12 outer TRAIN folds в каждом направлении.
4. Mean Source CV BACC ≥ **0.585809** (= M20 BACC 0.590809 − 0.005).
5. Mean Source CV macro-F1 ≥ **0.556899** (= M20 macro-F1 0.561899 − 0.005).
6. Максимальное снижение mean class recall против M18 ≤ **0.05**.
7. Не менее 5/8 Pack×direction contexts имеют BACC не ниже M18−0.01.

Любой fail означает STOP: никаких M21 final checkpoints, target features или target labels.

## 6. Условный strict zero-shot target stage

Только после Source GO:
- Обучить 6 frozen source-only моделей: 2 направления × 3 seeds; epoch count вывести из M21 outer-fold selections по уже принятому lower-median policy.
- Завершить и захешировать checkpoints до открытия target features.
- Запустить target inference без target fit/statistics/adaptation.
- Сохранить/hash prediction files и доказать точное покрытие keys; только затем загрузить target labels для scoring.
- Сравнить M21 с M18 и M20 на одном и том же sample/seed key set; проверить fallback path.

Target Research GO требует одновременно: mean BACC gain ≥ **0.02** vs M18; positive Pack×direction contexts ≥5/8; positive Packs ≥3/4; gains in both directions; positive seeds ≥2/3; macro-F1 не ниже M18; mean class-recall drop не более 0.05; exact prediction key coverage и fallback tests PASS.

Это research decision, не Production GO. M0, preprocessing и P8 defaults остаются неизменными при любом результате.

## 7. Запреты и stopping rules

Не использовать target labels/features/statistics для fit, selection, thresholding или tuning. Не запускать gate/dropout sweeps и не менять p после просмотра source outer TEST/target metrics. Остановить run при mismatch hash/schema/splits/keys, duplicate keys, missing class, non-finite tensors или leakage audit failure. M21 — ровно одна predeclared intervention.

## 8. Ожидаемые артефакты

Локальный каталог: `artifacts/m21_humidity_modality_dropout_20261225/`. Сохранить copied config, input hashes, run manifest, source gate, 72 outer metrics, outer predictions, 216 inner metrics, inner predictions, per-class metrics, confusion matrices, per-epoch gate histories, independent integrity audit и итоговый report. Checkpoints, feature cache и sample-level predictions не добавлять в Git.

**Текущий статус:** только протокол и config зарегистрированы; M21 code, py_compile, unit tests, smoke, Source CV и Target stage — NOT RUN.


## Source CV results — 2026-12-25

- **Research NO-GO.** M21 Source CV BACC 0.582499 (frozen minimum 0.585809); macro-F1 0.553692 (frozen minimum 0.556899).
- Delta vs M18: BACC -0.004925; macro-F1 -0.003796. Delta vs M20: BACC -0.008310; macro-F1 -0.008207.
- All 72 outer runs and 216 inner folds completed. Independent integrity audit PASS; prediction/metric key parity and true labels match M18/M20; per-inner-fold predictions, confusion matrices, class metrics and gate history are stored under artifacts/m21_humidity_modality_dropout_20261225/source_cv/.
- Target stage was not run: target_used=false; target_inference_authorized=false. No M21 target checkpoints or target predictions were created.
- Full audit report: artifacts/m21_humidity_modality_dropout_20261225/source_cv/INDEPENDENT_AUDIT_REPORT.md.
