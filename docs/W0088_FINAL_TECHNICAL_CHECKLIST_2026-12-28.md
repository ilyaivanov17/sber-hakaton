# W0088 — Final technical checklist mapping

**Status:** code/synthetic ready for review; real-data items BLOCKED. This maps the user checklist to actual evidence; it does not claim real Q40/Target validity.

## Stage A — signal / Q40

| Item | Status | Evidence |
|---|---|---|
| Temperature peak | PARTIAL / BLOCKED real | Q40 aggregate requires caller-supplied extrema p,m,q; synthetic W0078; no real peak detector/validation |
| Cooling and heating | PARTIAL | Q40 per-leg validation + W0082/W0084 exact mapping on synthetic; real sweeps absent |
| 390→295 service subcycle | PARTIAL | service_zone_mask excluded before filter in Q40-aware builder; no real service labels/detector |
| ~300 °C dwell | PARTIAL | same; synthetic only |
| Gas-exchange transitions | PARTIAL | W0048 annotation/service requirement; no automatic gas-transition detector; real annotations absent |
| Three segments purge/analyte/air | DONE synthetic | W0074/W0078/W0084; exact three phases |
| Temperatures below 200 °C | DONE synthetic | no universal 200 °C cutoff; W0074/W0078 tests |
| Missing/ADC sentinel | DONE synthetic / PARTIAL real | Q40 channel validity + accepted-channel/ADC before mapping; W0082 invalid-ADC test; real ADC validation absent |

## Stage B — transfer boundary

| Item | Status | Evidence |
|---|---|---|
| A→B and B→A | PARTIAL | separate directions in plans/protocol; no real training |
| Four Packs | PARTIAL | local cohorts template; no real run |
| Pack-local Analyte | DONE contract / legacy M13 forbidden | `source_plan.py` Pack:: labels; protected path; no cross-Pack pooling |
| Experiment ID → sensor | PARTIAL / BLOCKED physical | manifest file_A/file_B + sensor metadata; physical A/B not proven |
| Independent Target file inference | PARTIAL / BLOCKED | protected inference boundary + no label/stat input; official one-Pack path not finalized |
| No common Target statistics | DONE contract | target-sensor inference has no target batch fit; adaptation is separate; no real Target |
| Zero-shot and calibration | DONE design/tests; NOT RUN | adaptation protocol separate modes; no real calibration |
| Calibration examples excluded from BA | DONE contract/tests; NOT RUN real | complement/disjoint roster checks in `adaptation_protocol`/`deployment`; calibration budget UNKNOWN |

## Stage C — quality

| Item | Status | Evidence |
|---|---|---|
| Five synchronized pairs | UNKNOWN / BLOCKED | organizer count not fixed in repo; no pair manifest executed |
| Pack-specific metrics | INFRA READY; NOT RUN | metrics code; aggregate history only |
| Direction-specific metrics | INFRA READY; NOT RUN | A→B/B→A separate; no new run |
| Mean/std | INFRA; NOT RUN new | seed aggregation code; no new cohort result |
| Precision/recall | INFRA; historical only | metrics/report code; no new candidate |
| Confusion matrices | INFRA; historical only | target/historical reports; no new candidate |
| Missing BME688 | PARTIAL synthetic | optional BME not required by Q40-aware builder; real BME robustness not validated |
| Missing channels | DONE synthetic / PARTIAL real | Q40 channel validity + independent 17-channel masks; W0082 invalid ADC test |
| Quality vs calibration burden | NOT DONE | no calibration budget/real few-shot evaluation |

## Stage D — submission

| Item | Status | Evidence |
|---|---|---|
| Clean install | PASS local W0085 | fresh `.venv_w0085` Python 3.12.1, torch 2.16.0+cpu, NumPy 2.5.4; pip check clean; full pytest result in W0090 footer |
| Python/dependency pins | PARTIAL | Python 3.12.1/torch 2.16.0; NumPy 2.5.4 CI lock vs 2.5.5 P5 venv; CI 3.12.1 not rerun |
| Weights | NOT CREATED (forbidden) | no production checkpoints; protected checkpoint sidecar synthetic only |
| README | PARTIAL | W0080/W0089 updates; final real-run instructions pending |
| Full report | NOT DONE | template only |
| PDF 1–3 slides | NOT DONE | template only |
| Extended presentation | NOT DONE | template only |
| Public GitHub | NOT DONE | no push; PR state unchanged; current worktree uncommitted |
| Release checklist | PREPARED NOT PASSED | `docs/SUBMISSION_PACKAGE/SUBMISSION_CHECKLIST.md` gate open |
| Deadlines | UNKNOWN / BLOCKED | owner/organizer input absent |
