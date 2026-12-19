# PT-004D feature-ready gap-policy differential audit (P2.3)

**Дата:** 20.12.2026  
**Ветка:** `exp011-model-development`  
**Тип:** read-only full-dataset diagnostic; production gap policy is not selected.

## Цель и метод

После синхронизации P2.3 phase/sweep contract выполнен повторный bounded differential audit на всех accepted raw CSV. Использован `scripts/audit_feature_ready_gap_policies.py`; для каждого файла результат `PhaseSegmentationResult.feature_ready` взят непосредственно из проектной реализации, не пере реализован в audit script.

Сравнивались:
- baseline без практического Timestamp gap cutoff (все остальные границы — phase, Cycle, AMBIGUOUS/UNLABELED — сохраняются);
- cadence-relative cutoff 1.5×, 2×, 3×, 4×, 5× и 10×.

Разрыв разбивает непрерывный блок, когда соседние LABELED Timestamp в одной фазе и Cycle отличаются **строго больше** заданного cutoff. Медианная cadence для Pack_1–3 — 100 ms, Pack_4 — 50 ms, UNMAPPED — 51 ms. Cutoff — диагностические кандидаты, а не утверждённые аппаратные или organizer rules.

## Полнота аудита

| Проверка | Результат |
|---|---:|
| Inventory files | 6,040 |
| Accepted files evaluated | 6,021 / 6,021 |
| Rejected inventory files | 19 |
| Accepted files mapped to Pack/sensor | 5,752 |
| Accepted files UNMAPPED | 269 |
| Manifest pair rows evaluated | 2,876 / 2,876 |
| Pair rows evaluable under each of six policies | 2,876 |
| Normalization rejected rows | 0 |
| File errors | 0 |

В baseline без практического time cutoff готовы **6,021/6,021 файлов** и **2,876/2,876 пар** по текущему P2.3 gate (ровно три ordered phase blocks, один Cycle, cooling и heating sweeps не короче четырёх distinct temperature samples на каждом блоке).

## Общий эффект порогов

| Policy | Cutoff Pack_1–3 / Pack_4 / UNMAPPED (ms) | Files ready | Files newly lost | File retention | Pairs ready | Pairs newly lost | Pair retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5× | 150 / 75 / 76.5 | 3,428 | 2,593 | 56.9341% | 1,433 | 1,443 | 49.8261% |
| 2× | 200 / 100 / 102 | 5,341 | 680 | 88.7062% | 2,230 | 646 | 77.5382% |
| 3× | 300 / 150 / 153 | 5,997 | 24 | 99.6014% | 2,853 | 23 | 99.2003% |
| 4× | 400 / 200 / 204 | 6,005 | 16 | 99.7343% | 2,860 | 16 | 99.4437% |
| 5× | 500 / 250 / 255 | 6,008 | 13 | 99.7841% | 2,863 | 13 | 99.5480% |
| 10× | 1,000 / 500 / 510 | 6,020 | 1 | 99.9834% | 2,875 | 1 | 99.9652% |

«Newly lost» означает, что запись была ready в baseline без cutoff, но перестала быть ready при конкретной политике. Это не включает записи, уже неготовые в baseline (в данном прогоне таких записей не было).

## Paired records by Pack

В каждой ячейке указано **ready / baseline total**; число в скобках — newly lost pairs.

| Policy | Pack_1 | Pack_2 | Pack_3 | Pack_4 |
|---|---:|---:|---:|---:|
| 1.5× | 0 / 793 (793) | 412 / 415 (3) | 1,021 / 1,025 (4) | 0 / 643 (643) |
| 2× | 355 / 793 (438) | 414 / 415 (1) | 1,025 / 1,025 (0) | 436 / 643 (207) |
| 3× | 792 / 793 (1) | 415 / 415 (0) | 1,025 / 1,025 (0) | 621 / 643 (22) |
| 4× | 793 / 793 (0) | 415 / 415 (0) | 1,025 / 1,025 (0) | 627 / 643 (16) |
| 5× | 793 / 793 (0) | 415 / 415 (0) | 1,025 / 1,025 (0) | 630 / 643 (13) |
| 10× | 793 / 793 (0) | 415 / 415 (0) | 1,025 / 1,025 (0) | 642 / 643 (1) |

The paired table covers manifest rows only. The 269 UNMAPPED files are included in the all-file totals, not in paired Pack breakdowns.

## Interpretation and guardrails

1. **1.5× and 2× have substantial and Pack-dependent impact.** In particular, 1.5× makes every Pack_1 and Pack_4 pair non-ready; 2× loses 438 Pack_1 pairs and 207 Pack_4 pairs.
2. **3×–5× retain at least 99.2% of baseline-ready pairs overall.** At 3×, one Pack_1 pair and 22 Pack_4 pairs are lost. At 4× and 5×, all Pack_1–3 pairs remain ready; losses are confined to Pack_4 paired records.
3. **10× retains 2,875/2,876 pairs**, consistent with the earlier P1 diagnostic observation of a single affected measurement. This high retention alone does not prove that the cutoff represents the correct physical acquisition semantics.
4. The all-file and paired counts are not interchangeable: a pair is ready only when both sensor files are ready. File losses can therefore differ from newly lost pair counts.
5. The 10× value remains **PROVISIONAL / diagnostic only**. No multiplier is adopted as a production default; `max_timestamp_gap_ms` remains an explicit input. No organizer confirmation or official preprocessing parity is claimed.
6. This is a segmentation/readiness audit only. No resistance features, feature cache, training, inference, or target adaptation were performed.

## Verification record

Before the full-data audit, the user confirmed:
- full `tests\\torch_native` suite: **241/241 OK** (5.982 s);
- `py_compile` for the modified P2.3 preprocessing source and test modules: successful (no output/error).

The user then ran the read-only audit with expected inventory counts 6,040 total / 6,021 accepted. The console confirmed complete coverage, zero normalization rejects, and zero file errors.

## Next required investigation

Before selecting any production cutoff, inspect the individual measurements affected at 3×, 4×, 5× and 10×, including the actual phase/Cycle gap durations and whether the interruptions correspond to acquisition pauses or sensor/data anomalies. Keep the candidate policy unresolved until that review and, where required, organizer clarification are complete.
