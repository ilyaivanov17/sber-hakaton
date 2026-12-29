# P8 Final Submission Readiness Audit

**Date:** 21.12.2026. **Branch/HEAD:** `exp014-domain-shift`, `a8d5fc0`; no commit/push; no production preprocessing/model/inference changes. Scope limited to the four requested checks; no model sweeps/full evaluation. Raw data, caches and checkpoints remain local.

**Final Jupyter availability re-check:** no `jupyter*` command in PATH; no `jupyter`, `ipykernel`, `nbformat`, `nbclient`, `jupyter_client` or `jupyter_core` package in either project venv or any discovered local Python interpreter; no conda/mamba/Jupyter kernelspec; no Jupyter VS Code extension or user-level Jupyter executable. Nothing was installed or downloaded. **Jupyter execution remains the sole unverified limitation.**

| # | Check | Status | Evidence |
|---|---|---|---|
| 1 | Notebook compatibility with a **real Jupyter Kernel** | **FAIL — not verified** | Jupyter, jupyter-nbconvert, nbformat, nbclient, ipykernel and papermill are absent from the project venvs and checked system Pythons. Static checks only: valid nbformat JSON, 5 code cells compile, no magics/IPython-only calls, cwd handles `submission/` and repo root. This is **not** a Jupyter execution; no success is claimed. |
| 1b | Notebook **code cells** executed in a real Python process (supplemental) | **PASS** | Local sequential cell runner, clean CPU venv (Python 3.12.1/torch CPU), offline env: default M0 14/14; optional full (2-epoch Pack_2 MLP training + M0/M2/M3) M0 14/14, M2 14/14, M3 12 + 2 calibration excluded; multi-run A/B M0 14/14. Logs: `verification/notebook_*_cells.json`. |
| 2 | Raw inference smoke, all **4 Packs × 2 directions**, existing checkpoints | **PASS** | Seed-42 MLP primary checkpoints, 2 raw files/class, **8/8 runs**, **112 rows**, M0 14/14 each; 0 mismatches vs P4 seed-42 cache predictions; metadata pack/source/target/order/input-file checks pass; offline via `run_p8_inference.cmd`. Evidence: `verification/final_audit_raw_runs.json`, `runs/final_audit_raw/`. |
| 3 | `run_p8_training.cmd` → correct source-only checkpoint for final inference | **PASS** | Produced manifest + 2 checkpoints (`Pack_2_A_to_B`, `Pack_2_B_to_A`, MLP); pack/direction/source/target sensors correct; checkpoint class order exactly `Pack_2::air,Analyte_1..6`; training uses source-sensor tensors only, target tensors opened after fit; no target-label use in fitting or model selection (no target-based early stopping; target metrics are evaluation-only). Existing focused tests: **28 OK, 2 skipped**. Inference with the newly trained manifest: 14/14, exit 0. **Scope note:** `run_p8_training.cmd` trains `primary_paired` source-sensor checkpoints, not the unpaired `source_only` variant; 2 epochs was integration smoke only, not quality. |
| 4 | Filename-stem ID uniqueness across folders and metadata mapping | **PASS** | All **5,752** raw file stems in the measurement manifest are globally unique (0 duplicates); 112 audit stems across 4 Pack folders/2 directions unique; `sample_ids_in_order`, `input_file` and selected-target mapping match; duplicate-stem `--csv-list` rejected with exit 2 by the existing guard. |

## Findings and minimal fixes

1. **Jupyter kernel compatibility remains an open verification gap** — Jupyter tooling is not installed locally. No code fix is justified; the CMD path (`run_p8_inference.cmd` / `run_p8_training.cmd`) is verified offline, and notebook code cells were executed by the local runner. Do not treat the notebook as Jupyter-kernel-tested until opened in an actual Jupyter environment.
2. **No product defects found** in raw inference, training/source isolation, checkpoint class order, or sample-ID handling. No production code/preprocessing/checkpoint changes were made.
3. **Audit harness fixes only:** `verification/final_audit_raw_smoke.py` initially omitted dataset-root/PYTHON_EXE propagation; corrected in the audit helper. CMD wrappers require `PYTHON_EXE` to point to the torch environment (documented in `README.md`); default `py` here lacks torch.
4. **No additional fixes made**; raw audit failure directories (`runs/final_audit_raw_failed_run1/2`) are preserved local debug artifacts.

## Verdict

Submission is **ready on the verified local paths** (CMD M0 default; optional M2/M3; training→inference; all-Pack raw smoke). The only failing/blocked row is **real Jupyter-kernel execution**, which was not possible with local tooling and is explicitly recorded as not verified. No research or full-suite rerun was performed.
