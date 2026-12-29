@echo off
setlocal
for %%I in ("%~dp0..") do set "REPO=%%~fI"
if not defined PYTHON_EXE set "PYTHON_EXE=py"
if not defined P8_MODE set "P8_MODE=M0"
if not defined P8_RUN_ID set "P8_RUN_ID=Pack_2_B_to_A_primary_paired_mask_aware_mlp_7000_128_64_7_gelu"
if not defined P8_MEASUREMENT_SENSOR set "P8_MEASUREMENT_SENSOR=A"
if not defined P8_CALIBRATION_ANALYTE set "P8_CALIBRATION_ANALYTE=Analyte_1"
if not defined P8_OUT_DIR set "P8_OUT_DIR=%REPO%\submission\runs\cmd_inference"
if not defined P8_INPUT_DIR set "P8_INPUT_DIR=%REPO%\submission\inputs"
if not defined P8_CHECKPOINT_MANIFEST set "P8_CHECKPOINT_MANIFEST=%REPO%\data\processed\p4_transfer_checkpoints_20261221\checkpoint_manifest.json"
if not defined P8_CONFIG set "P8_CONFIG=%REPO%\configs\pt004_provisional_pipeline.json"

if /I not "%P8_MODE%"=="M0" if /I not "%P8_MODE%"=="M2" if /I not "%P8_MODE%"=="M3" (
  echo ERROR: P8_MODE must be M0, M2 or M3.
  exit /b 2
)
if not exist "%P8_INPUT_DIR%\raw_files.txt" (
  echo ERROR: raw file list not found: "%P8_INPUT_DIR%\raw_files.txt"
  echo Run the notebook input-preparation cell or set P8_INPUT_DIR.
  exit /b 2
)
if not exist "%P8_OUT_DIR%" mkdir "%P8_OUT_DIR%"

set "OVERWRITE_ARG="
if /I "%P8_OVERWRITE%"=="1" set "OVERWRITE_ARG=--overwrite"

if /I "%P8_MODE%"=="M3" if not defined P8_CALIBRATION_MANIFEST set "P8_CALIBRATION_MANIFEST=%P8_INPUT_DIR%\calibration_manifest.csv"
if /I "%P8_MODE%"=="M3" if not exist "%P8_CALIBRATION_MANIFEST%" (
  echo ERROR: calibration manifest not found: "%P8_CALIBRATION_MANIFEST%"
  exit /b 2
)

if /I "%P8_MODE%"=="M3" (
  "%PYTHON_EXE%" "%REPO%\scripts\predict_7class_checkpoint.py" --checkpoint-manifest "%P8_CHECKPOINT_MANIFEST%" --run-id "%P8_RUN_ID%" --config "%P8_CONFIG%" --csv-list "%P8_INPUT_DIR%\raw_files.txt" --measurement-sensor "%P8_MEASUREMENT_SENSOR%" --mode M3 --calibration-manifest "%P8_CALIBRATION_MANIFEST%" --calibration-analyte "%P8_CALIBRATION_ANALYTE%" --out "%P8_OUT_DIR%\M3_predictions.csv" --metadata-out "%P8_OUT_DIR%\M3_metadata.json" --device cpu --threads 8 %OVERWRITE_ARG%
) else (
  "%PYTHON_EXE%" "%REPO%\scripts\predict_7class_checkpoint.py" --checkpoint-manifest "%P8_CHECKPOINT_MANIFEST%" --run-id "%P8_RUN_ID%" --config "%P8_CONFIG%" --csv-list "%P8_INPUT_DIR%\raw_files.txt" --measurement-sensor "%P8_MEASUREMENT_SENSOR%" --mode "%P8_MODE%" --out "%P8_OUT_DIR%\%P8_MODE%_predictions.csv" --metadata-out "%P8_OUT_DIR%\%P8_MODE%_metadata.json" --device cpu --threads 8 %OVERWRITE_ARG%
)
if errorlevel 1 exit /b 1
echo Done: %P8_OUT_DIR%
endlocal
