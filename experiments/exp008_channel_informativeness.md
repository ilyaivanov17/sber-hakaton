# EXP-008 — диагностика информативности каналов и ошибок переноса

**Статус:** локальная компиляция, smoke/full run и unit tests подтверждены пользователем 18.12.2026; содержательный review результатов ещё не выполнен.  
**Назначение:** определить, какие каналы несут описательную информацию о классах, насколько ранжирование каналов устойчиво на TRAIN folds и как OOF-ошибки соотносятся с target-side mask support.  
**Production preprocessing / baseline cache:** не изменяются.

## 1. Научные вопросы

1. Есть ли устойчивые различия классов в отдельных conductance channels отдельно для сенсоров A/B?
2. Совпадает ли ранжирование каналов между сенсорами и временными TRAIN folds?
3. Какие пары классов чаще всего путаются в SVC_RBF OOF predictions?
4. Сопровождаются ли ошибки низким покрытием маски целевого сенсора?
5. Насколько Pack_4 позволяет сравнивать A/B на общей абсолютной температурной координате?

EXP-008 — диагностика, а не проверка нового классификатора. Ни один канал не выбирается по all-data или TEST статистике.

## 2. Inputs and data integrity

- Local feature cache: data/processed/baseline_features/ (feature_manifest.csv and NPZ with X_A/X_B arrays of shape 36×100).
- Primary folds: reports/baseline/fold_assignments.csv (date-blocked, Pack-scoped).
- Protocol: configs/baseline_protocol.json; canonical grid defaults to 168–395 °C with 100 bins.
- Optional OOF predictions: reports/exp006_embargo_00/predictions.csv; only SVC_RBF rows are included.

Before loading any tensor, the script verifies unique manifest sample IDs, one TEST assignment per sample, Pack/class agreement, complete cache coverage and presence of every NPZ file. An invalid tensor or cache item aborts the run; it is not silently dropped.

A sample contributes 2 sensors × 2 phases × 17 channel rows. The phase mask is shared by all 17 channels in the current tensor representation. A channel with no valid measurement is missing/NaN, never replaced with an observed zero.

## 3. Channel statistics

For each Pack × phase × sensor × channel, the script reports:
- number of measurements and measurements with at least three valid grid points;
- valid and missing measurement percentages;
- median valid grid points and mask coverage;
- median of per-measurement signal medians and the IQR across those medians;
- median within-measurement IQR;
- number of observed classes and classes meeting the minimum sample count;
- near-zero variability and near-zero signal flags.

Near-zero variability is a numeric heuristic: IQR of measurement medians ≤ max(1e-12, 1e-6 × absolute median). The threshold is included in the CSV. This flag is not an assertion that the channel is physically useless.

## 4. Class separability

Within each Pack × phase × sensor × channel, sample-level medians are grouped by class. A class enters the separation calculation only when it has at least five valid measurements (configurable via exp008_min_class_samples in baseline_protocol.json; default 5).

- Between-class distance: range of class medians and mean pairwise distance between class medians.
- Within-class spread: median of class-specific IQRs.
- Between/within ratio: between-class median range divided by median within-class IQR; undefined when the denominator is zero or near zero.
- Pairwise distribution overlap: average and maximum shared-bin histogram overlap coefficient over class pairs. Values near 1 indicate more overlap; values near 0 indicate less overlap. It is descriptive and sensitive to binning/sample count.

The all-measurement CSV is marked descriptive_not_for_feature_selection. No TEST-derived global ranking may be used to choose channels.

## 5. Fold stability and separation of TRAIN / TEST

For each existing fold, sensor, phase and channel:
- TRAIN class statistics are calculated only from that fold's TRAIN measurements.
- TEST statistics are calculated separately and emitted with diagnostic-only names.
- TRAIN channel rank is determined only by TRAIN between/within ratio.
- The mean/std TRAIN rank and top-3 frequency are summarized across folds.
- TEST rank is explicitly labeled diagnostic only and never contributes to TRAIN rank summaries.

The measurements in TRAIN may recur across several folds by design. Fold ranks are fold-specific; do not treat fold rows as independent samples for significance testing.

## 6. OOF confusion and support analysis

When --predictions is supplied:
- only SVC_RBF predictions are read;
- a full confusion matrix is emitted separately for each Pack and direction;
- off-diagonal class-pair counts are reported separately;
- target-side mask support is selected by direction: B for A_to_B and B_to_B, A for B_to_A and A_to_A;
- error rates are summarized by the minimum of cooling/heating target-side coverage bins: 0–<25%, 25–<50%, 50–<75%, and 75–100%.

Coverage/error co-occurrence is descriptive. It does not prove that low mask coverage caused an error. It does not evaluate channel-specific causal attribution because the current mask is shared across channels.

## 7. Pack_4

For Pack_4 the script reports per-sensor temperature support using the canonical absolute grid and the support of the A∩B mask separately. A_vs_B rows with zero common support have missing support min/max. They must not be described as zero signal shift or as curves with zero error.

The mask only records support on the canonical grid; this is not a raw-temperature reconstruction and does not establish that the current grid/selector is the organizers' official inference rule.

## 8. Output files

Written locally to reports/exp008_channel_informativeness/:
- exp008_channel_summary.csv
- exp008_class_separability.csv
- exp008_fold_stability.csv
- exp008_oof_confusion_summary.csv
- exp008_class_pair_errors.csv
- exp008_pack4_support.csv
- exp008_oof_support_error.csv (additional support/error cross-tab)
- exp008_oof_channel_error_diagnostic.csv (source-TRAIN class-centroid margin by channel for OOF samples; univariate diagnostic, not SVC attribution)
- report.md

No raw CSV, NPZ cache, full feature tensors or prediction dump is copied to the report directory or committed to GitHub. All generated EXP-008 CSV/report artifacts are ignored by .gitignore.

## 9. Commands (Windows CMD)

Compile and test:

    py -m py_compile scripts\mox_exp007_domain_shift.py scripts\mox_exp008_channel_informativeness.py tests\test_exp007_domain_shift.py tests\test_exp008_channel_informativeness.py
    py -m unittest discover -s tests -p test_exp007_domain_shift.py -v
    py -m unittest discover -s tests -p test_exp008_channel_informativeness.py -v
    py -m unittest discover -s tests -v

Optional smoke run (reads only the first 40 measurements; skips fold stability and OOF):

    py scripts\mox_exp008_channel_informativeness.py --max-samples 40 --out reports\exp008_channel_informativeness_smoke

Full run with confusion/support tables:

    py scripts\mox_exp008_channel_informativeness.py --predictions reports\exp006_embargo_00\predictions.csv --out reports\exp008_channel_informativeness

Expected full-data counts for this dataset: 2,439 measurements and 165,852 channel rows (2 sensors × 2 phases × 17 channels per measurement). The full fold-stability output should contain 12 total date folds × 2 phases × 2 sensors × 17 channels = 816 rows. OOF confusion cell count depends on observed labels per Pack/direction; prediction coverage should be checked.

## 10. Interpretation and next decision

Do not automatically move to robust normalization, feature selection or domain adaptation. First inspect whether TRAIN-only channel ranks are stable, whether class overlap is intrinsically high, and whether errors concentrate in low target mask coverage. A candidate normalization experiment requires a separate protocol, source TRAIN-only fitted parameters, untouched date-fold TEST evaluation and confirmation that the required target-sensor information is legal/available at inference.

All existing EXP-001–EXP-007 metrics remain unchanged. The preprocessing reconstruction still requires comparison with the official organizers' notebook.


For channel-level OOF context, the optional channel-margin table compares each target TEST sample's one-channel median with class medians estimated on the source-side TRAIN fold only. Positive margin means the sample is closer to its true-class source median than to the nearest other-class median. Compare margins for correct and incorrect OOF predictions. This is a univariate diagnostic and must not be presented as attribution of the multivariate RBF SVC. The script validates that every OOF prediction belongs to the fold's TEST split and that the prediction's true label matches the feature manifest.


## 11. Локальная проверка выполнения (18.12.2026)

Пользователь подтвердил:
- `py_compile` для EXP-007/EXP-008 scripts и tests завершился без ошибок;
- focused EXP-007 tests после корректировки ожидания квартилей прошли; полный `py -m unittest discover -s tests -v`: **44 tests, OK**;
- smoke run: 40 measurements, 2 720 channel rows, 0 errors;
- full run с `reports/exp006_embargo_00/predictions.csv`: 2 439 measurements, 165 852 channel rows, 816 fold-stability rows, 576 OOF confusion rows, 0 errors.

Это подтверждает корректное выполнение диагностического кода на локальном cache в рамках проверенных assertions. Это не доказывает полезность конкретных каналов и не является новой оценкой классификатора. Локальные `report.md` и CSV не коммитятся; их содержательный анализ должен предшествовать любому новому preprocessing/model experiment. Production preprocessing и baseline cache не менялись.
