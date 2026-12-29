@echo off
setlocal
for %%I in ("%~dp0..") do set "REPO=%%~fI"
if not defined PYTHON_EXE set "PYTHON_EXE=py"
if not defined P8_TRAIN_PACKS set "P8_TRAIN_PACKS=Pack_2"
if not defined P8_TRAIN_MODELS set "P8_TRAIN_MODELS=mlp"
if not defined P8_TRAIN_MAX_EPOCHS set "P8_TRAIN_MAX_EPOCHS=30"
if not defined P8_TRAIN_SEED set "P8_TRAIN_SEED=42"
if not defined P8_THREADS set "P8_THREADS=8"
if not defined P8_TRAIN_OUT set "P8_TRAIN_OUT=%REPO%\submission\runs\training"
if not defined P8_TRAIN_CKPT_DIR set "P8_TRAIN_CKPT_DIR=%REPO%\submission\runs\training_checkpoints"
if not defined P8_CACHE_ROOT set "P8_CACHE_ROOT=%REPO%\data\processed"
if not defined P8_MEASUREMENT_MANIFEST set "P8_MEASUREMENT_MANIFEST=%REPO%\reports\competition_transfer_7class\measurement_manifest.csv"
if not defined P8_FOLD_ASSIGNMENTS set "P8_FOLD_ASSIGNMENTS=%REPO%\reports\competition_transfer_7class\fold_assignments.csv"
if not defined P8_PROTOCOL set "P8_PROTOCOL=%REPO%\configs\competition_transfer_protocol.json"

echo Training transfer checkpoints from existing local caches...
echo Packs: %P8_TRAIN_PACKS%  Models: %P8_TRAIN_MODELS%  Epochs: %P8_TRAIN_MAX_EPOCHS%
"%PYTHON_EXE%" "%REPO%\scripts\run_7class_transfer_eval.py" --cache-root "%P8_CACHE_ROOT%" --manifest "%P8_MEASUREMENT_MANIFEST%" --fold-assignments "%P8_FOLD_ASSIGNMENTS%" --protocol "%P8_PROTOCOL%" --out "%P8_TRAIN_OUT%" --mode transfer --variants primary --models %P8_TRAIN_MODELS% --packs %P8_TRAIN_PACKS% --save-checkpoints "%P8_TRAIN_CKPT_DIR%" --max-epochs %P8_TRAIN_MAX_EPOCHS% --seed %P8_TRAIN_SEED% --threads %P8_THREADS% --device cpu
if errorlevel 1 exit /b 1
echo Checkpoints: "%P8_TRAIN_CKPT_DIR%\checkpoint_manifest.json"
echo Next: set P8_CHECKPOINT_MANIFEST to that file and P8_RUN_ID to a run ID, then run submission\run_p8_inference.cmd
endlocal
