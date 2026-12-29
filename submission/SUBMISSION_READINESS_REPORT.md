# P8 Submission Readiness Report

**Final audit (21.12.2026):** see `P8_FINAL_AUDIT.md` — CMD raw inference (all 4 Packs × 2 directions), training/source-only checkpoint and sample-ID checks PASS; **real Jupyter-kernel compatibility is NOT VERIFIED** because Jupyter tooling is absent locally.

**Status:** ready for local submission run; **branch `exp014-domain-shift`, HEAD `a8d5fc0`; no commit/push; production preprocessing, ADC policy, model and inference unchanged.** Submission package: `submission/`; raw data, caches and checkpoints remain local.

## Deliverables

- `submission/P8_SUBMISSION.ipynb` — final notebook: optional training or existing-checkpoint load → target raw-file selection → preprocessing/transfer → predictions CSV + metadata → submission manifest. Default **M0**; M2/M3 explicit optional flags.
- `submission/run_p8_inference.cmd`, `submission/run_p8_training.cmd` — Windows CMD wrappers around existing `scripts/predict_7class_checkpoint.py` and `scripts/run_7class_transfer_eval.py`.
- `submission/README.md` — Windows CMD commands, inputs, modes, limitations.
- `submission/verification/` — actual notebook cell-execution logs and method note.
- Local run artifacts under `submission/runs/`; `submission/SUBMISSION_READINESS_REPORT.md` (this file).
- No duplicate model/preprocessing code; existing `p7_inference.py`, checkpoint infrastructure and feature pipeline are reused.

## Actual checks performed

Environment: clean CPU venv **Python 3.12.1, torch 2.16.0+cpu, NumPy 2.5.5**, CUDA disabled. Offline: execution used unroutable `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` and `PIP_NO_INDEX=1`; all runs succeeded.

1. **Notebook default (M0 only):** all 5 code cells executed sequentially via the local cell runner; exit 0. Inputs: 14 existing Pack_2 raw A files (2/class); checkpoint Pack_2 B→A MLP seed42; M0 = 14/14 predicted, `strict_zero_shot=true`, `target_batch_statistics_rows=0`. Log: `verification/notebook_default_cells.json`.
2. **Notebook full (training + M0/M2/M3):** optional training produced checkpoints + `checkpoint_manifest.json` (Pack_2 MLP, **2 epochs only — integration smoke, not quality**); M0 14/14; M2 14/14 (target stats rows 14); M3 12 predicted, 2 calibration rows excluded, evaluation 12. All cells ok, exit 0. Log: `verification/notebook_full_cells.json`.
3. **Notebook multi-run:** two M0 runs (target sensors A and B) executed; 14/14 predicted each; log: `verification/notebook_multirun_cells.json`.
4. **CMD wrappers:** offline `run_p8_inference.cmd` for M0, M2, M3 — exit 0; `run_p8_training.cmd` (Pack_2 MLP, 2 epochs) — exit 0; inference using the **newly trained manifest** — exit 0. M3 calibration manifest auto-detection was fixed and re-tested.
5. **Guards/outputs:** M0 strict, zero target statistics/calibration; M2 non-strict, unlabeled batch stats; M3 calibration/evaluation disjoint (2+12), calibration rows unpredicted; sample order preserved; per-run CSV + metadata JSON and `submission_run_manifest.json` hashes verified; notebook M0 predictions match CMD M0 for the same checkpoint/inputs.
6. **Notebook execution method:** Jupyter/nbconvert are not installed in the local environments; therefore cells were executed sequentially in one Python namespace by a local cell runner, **not via a Jupyter kernel**. The `.cmd` path was verified independently and requires no Jupyter.

## Limitations / not claimed

- Notebook was **not** executed under a Jupyter kernel (tooling absent); only its code cells were executed as above.
- Smoke coverage: 14 raw files for one context, plus a 2-epoch Pack_2 MLP training integration run and two-run M0 check. Full 16-context / 32-checkpoint / 2,717-sample evaluation and full 30-epoch retraining were **not** rerun here; existing P4/P5/P7 metrics remain the reference. Two-epoch BA values are not submission metrics.
- Raw mode uses raw filename stems as sample IDs (existing CLI contract); cache-mode inference is available via the existing CLI, not exercised by this notebook smoke.
- M0 remains the strict default; M2/M3 are non-strict optional modes. Official aggregation (Q11/Q15 etc.) is still open; no single official score is claimed.
- Linux/Ubuntu runtime not tested; Windows local run is permitted and verified.

## Recommended next step

Freeze the submission package. For the final chosen checkpoint/context(s), run `P8_SUBMISSION.ipynb` (or `run_p8_inference.cmd`) with **M0 default** and keep outputs local; if weights must be shipped/retrained, run `run_p8_training.cmd` with fresh output dirs and the intended packs/models/epochs. No further research or root-cause diagnosis is required.
