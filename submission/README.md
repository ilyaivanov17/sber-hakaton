# P8 Competition Submission — notebook and Windows CMD launch package

**Default mode: M0 strict zero-shot.** M2 (unlabeled target-batch z-score) and M3 (one-analyte few-shot) are explicit optional, non-strict modes. Never report M2/M3 as M0. Production preprocessing, model, ADC policy and existing checkpoints are unchanged.

## Contents

- `P8_SUBMISSION.ipynb` — final competition notebook: optional checkpoint training or loading → target raw-file selection → existing preprocessing/inference → transfer → predictions CSV + metadata + submission manifest.
- `run_p8_inference.cmd` — offline inference wrapper around existing `scripts/predict_7class_checkpoint.py`.
- `run_p8_training.cmd` — optional retraining wrapper around existing `scripts/run_7class_transfer_eval.py` with `--save-checkpoints`.
- `verification/` — actual CPU smoke execution logs (`notebook_*_cells.json`) and method note.
- Local run artifacts (`runs/`): inputs, predictions, metadata, checkpoints, manifests. **Not committed.**

## Environment (Windows CMD)

```bat
cd /d <REPO>
set "PYTHON_EXE=<PYTHON_WITH_TORCH_AND_NUMPY>"
set "MOX_DATA_ROOT=<DATASET_ROOT>"
```

Use the project's clean CPU venv (Python 3.12.1, torch CPU, NumPy) or any compliant local Python ≥3.11 with `requirements-competition.txt`. No internet is needed for inference or training.

## Quick start: notebook (M0 default)

```bat
set "MOX_DATA_ROOT=<DATASET_ROOT>"
set "P8_OUT_DIR=submission\runs\demo"
set "P8_RUN_IDS=Pack_2_B_to_A_primary_paired_mask_aware_mlp_7000_128_64_7_gelu"
start "" jupyter notebook submission\P8_SUBMISSION.ipynb
```

Run all cells. Default behavior loads `data/processed/p4_transfer_checkpoints_20261221/checkpoint_manifest.json`, selects 2 target raw files per class for the run's target sensor, and runs **M0** only. Outputs:

- `submission/runs/demo/<run_id>/M0_predictions.csv`
- `submission/runs/demo/<run_id>/M0_metadata.json`
- `submission/runs/demo/submission_run_manifest.json`

Optional explicit modes: set `P8_RUN_M2=1` and/or `P8_RUN_M3=1` before executing; outputs are separate `M2_*`/`M3_*`; calibration rows are excluded from evaluation. For M3, set `P8_CALIBRATION_ANALYTE=Analyte_1` (default) and ensure calibration rows exist.

Multiple runs: `set "P8_RUN_IDS=run1,run2,..."`. Full retraining: set `P8_RUN_TRAINING=1`, `P8_TRAIN_OUT`, `P8_TRAIN_CKPT_DIR` (fresh), `P8_TRAIN_PACKS`, `P8_TRAIN_MODELS`, `P8_TRAIN_MAX_EPOCHS` (default 30).

## Offline CMD launch (no Jupyter required)

Generate raw inputs first (notebook input-preparation cell writes `raw_files.txt`, `calibration_manifest.csv`, `selected_targets.csv`), then:

```bat
set "PYTHON_EXE=<PYTHON_WITH_TORCH_AND_NUMPY>"
set "P8_INPUT_DIR=submission\runs\demo\inputs\Pack_2_B_to_A_primary_paired_mask_aware_mlp_7000_128_64_7_gelu"
set "P8_OUT_DIR=submission\runs\cmd_inference"
set "P8_MODE=M0"
submission\run_p8_inference.cmd
```

Modes: `P8_MODE=M0` (default), `M2`, `M3`. M3 uses `P8_INPUT_DIR\calibration_manifest.csv` unless `P8_CALIBRATION_MANIFEST` is set. Add `set "P8_OVERWRITE=1"` to replace existing outputs. Checkpoint/target overrides: `P8_CHECKPOINT_MANIFEST`, `P8_RUN_ID`, `P8_MEASUREMENT_SENSOR`, `P8_CONFIG`.

### Optional training from scratch

```bat
set "P8_TRAIN_PACKS=Pack_1 Pack_2 Pack_3 Pack_4"
set "P8_TRAIN_MODELS=mlp cnn"
set "P8_TRAIN_MAX_EPOCHS=30"
set "P8_TRAIN_OUT=submission\runs\training"
set "P8_TRAIN_CKPT_DIR=submission\runs\training_checkpoints"
submission\run_p8_training.cmd
set "P8_CHECKPOINT_MANIFEST=submission\runs\training_checkpoints\checkpoint_manifest.json"
set "P8_RUN_ID=<run_id from checkpoint_manifest.json>"
set "P8_MEASUREMENT_SENSOR=<target sensor of that run>"
submission\run_p8_inference.cmd
```

`P8_TRAIN_OUT` and `P8_TRAIN_CKPT_DIR` must be new/empty; use fresh paths for each retrain. Training uses the existing caches (`data/processed`), seeds/config and PyTorch-only path. Bounded smoke used `--max-epochs 2`; quality metrics from a 2-epoch smoke are not submission metrics.

## Input contract

- `raw_files.txt`: one raw CSV path per line. Raw-mode sample IDs are raw filename stems; raw processing requires the existing `UserLabel`/phase annotations.
- `calibration_manifest.csv` (M3 only): `sample_id,class_label`; for raw mode `sample_id` is the raw filename stem; all labels must equal the single `--calibration-analyte`.
- Cache-mode inference is available directly via `scripts/predict_7class_checkpoint.py --cache-dir ... --sample-ids-file ...`; the notebook uses raw files to exercise preprocessing end-to-end.

## Protocol notes

- **M0** is the only strict zero-shot mode and the default; it rejects calibration labels and uses no target statistics.
- **M2** is transductive (target batch required) and **M3** is few-shot (one known analyte); both are optional and non-strict.
- BME688 is never required. No internet access is used by inference; verification ran with unroutable proxy variables and `PIP_NO_INDEX=1`.
- Raw CSV, caches, checkpoints and sample-level predictions remain local; do not add them to Git.

## Verified in this session

Notebook code cells were executed sequentially in one Python namespace in the clean CPU venv (Jupyter/nbconvert are not installed locally; this was **not** a Jupyter-kernel execution). Logs: `verification/notebook_default_cells.json` (M0 default, exit 0) and `verification/notebook_full_cells.json` (2-epoch training + M0/M2/M3, exit 0). CMD wrappers were run offline for M0/M2/M3, training, and inference with the newly trained manifest (all exit 0). See `SUBMISSION_READINESS_REPORT.md`.
