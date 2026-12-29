# W0079 — аудит provenance-интеграции Q40 и Phase-Residual

**Дата:** 28.12.2026  
**Статус:** STATIC AUDIT COMPLETE; CODE INTEGRATION NOT COMPLETE.  
**Режим:** только чтение исходного кода и документации. Реальные данные, raw CSV, cache, labels, predictions, checkpoints и Target не открывались.

## 1. Цель

Проверить, доказывает ли текущая функция `build_q40_eligible_phase_residual_sample(...)`, что тензоры Phase-Residual построены из того же raw-файла, Timestamp axis, Q40 masks и feature-build configuration, которые покрывает `Q40AggregateAttestation`.

## 2. Что подтверждено в коде

Проверены:
- `src/torch_native/q40_attestation.py`;
- `src/torch_native/phase_residual_builder.py`;
- `src/torch_native/preprocessing/pipeline.py`;
- `src/torch_native/preprocessing/paired_vcycle.py`;
- `tests/torch_native/test_q40_attestation.py`;
- W0052, W0060, W0078 и Q40 eligibility contract.

Текущая граница W0078 проверяет:
- aggregate attestation и его canonical digest;
- `feature_ready`;
- совпадение `source_path` с relative path из identity;
- фиксированные shape/dtype и конечность тензоров;
- базовую семантику residual masks и непустую поддержку.

## 3. Найденный provenance gap

Текущая граница **не доказывает**:

1. **Raw-file binding.** `Q40FileIdentity.raw_file_sha256` не сравнивается с SHA-256 файла, из которого реально построены `PhaseResidualBuildResult` tensors.
2. **Timestamp binding.** `identity.timestamp_axis_sha256` не сверяется с Timestamp axis, использованной builder.
3. **Attestation binding.** В builder result отсутствует проверяемая ссылка на `attestation.aggregate_digest`.
4. **Config binding.** Builder сохраняет `config_fingerprint`, но opt-in boundary его не проверяет и не включает в binding.
5. **Mask projection.** Q40 masks существуют на исходном Timestamp axis, а builder outputs — на интерполированной температурной сетке `[3,2,17,100]`. Текущая граница не доказывает, что исходные temperature/channel eligibility masks применялись до фильтрации и интерполяции и что каждая точка выходной сетки имеет допустимую поддержку.
6. **Tensor origin.** Тензоры проверяются по форме, dtype и finite values, но их происхождение не связано с attested input. Подмена тензоров при сохранении совпадающего пути может пройти текущие проверки.

Это не просто недостающие поля метаданных. Для корректного решения builder должен потреблять Q40 masks на исходных Timestamp indices, исключать неeligible samples до фильтрации/интерполяции, фиксировать точные source-index support для каждого направления/фазы и связывать результат с raw/config/attestation digests.

## 4. Решение W0079

**Не добавлять поверхностную проверку только по пути или только по SHA-256 тензоров.** Она не докажет соответствие масок и интерполяционной поддержки.

Безопасный будущий контракт:
- raw-file SHA-256 вычисляется из того же файла, который прочитал builder;
- per-phase Timestamp axes строятся из тех же нормализованных групп, что и builder, и точно сверяются с attestation;
- Q40 temperature eligibility и per-channel eligibility применяются к source samples до фильтрации/интерполяции;
- selected cooling/heating source indices и их общая trough-связь сохраняются в provenance;
- для каждой выходной grid point проверяется, что её interpolation support состоит только из eligible source points соответствующего канала;
- builder result несёт immutable binding: raw SHA-256, combined Timestamp digest, aggregate digest, feature-config fingerprint, builder/code version и digest проекции масок/support;
- opt-in boundary независимо пересчитывает binding и отклоняет несовпадение;
- legacy PT-005 builder остаётся `Q40_UNVERIFIED`; `target_feature_eligible=False`.

## 5. Проверка и ограничения

- Статический разбор исходников завершён.
- `py -3.12 -m py_compile` для Q40/Phase-Residual модулей и тестов прошёл.
- Runtime-тесты W0079 не запускались: в Python 3.12.1 отсутствует PyTorch.
- Никаких реальных файлов, cache, annotations, Source OOF, обучения, inference, Target или BACC не использовали.

**Disposition:** provenance gap подтверждён; безопасная реализация пока не закрыта. W0079 не считается полностью реализованным и не даёт разрешения на обучение. До полноценной интеграции builder outputs нельзя считать доказанно связанными с Q40 masks.

## 6. Следующая техническая задача

После восстановления Python 3.12 + PyTorch реализовать typed builder binding и точную source-index → temperature-grid mask projection на синтетических fixtures. Обязательные adversarial tests: тот же путь/подменённые тензоры, другой raw hash, другой Timestamp axis, другой aggregate digest, другой config fingerprint, исключённый source point в interpolation support, ADC-censored channel при сохранении temperature support. Ни один тест не должен читать реальные данные.
