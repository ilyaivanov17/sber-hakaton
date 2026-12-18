# EXP-008 — Channel informativeness audit

This script reads the local baseline feature cache and date-blocked folds. It does not rebuild features, train a model, fit a scaler or alter the production pipeline.

See experiments/exp008_channel_informativeness.md for definitions and limitations.

From the repository root in Windows CMD:

    py -m py_compile scripts\mox_exp008_channel_informativeness.py tests\test_exp008_channel_informativeness.py
    py -m unittest discover -s tests -p test_exp008_channel_informativeness.py -v
    py scripts\mox_exp008_channel_informativeness.py --max-samples 40 --out reports\exp008_channel_informativeness_smoke
    py scripts\mox_exp008_channel_informativeness.py --predictions reports\exp006_embargo_00\predictions.csv --out reports\exp008_channel_informativeness

The full command expects all 2,439 feature pairs. It creates channel summaries, class separability, TRAIN-only fold rank stability and A/B rank agreement, OOF confusion and target-side mask coverage tables, source-TRAIN channel-margin diagnostics (validates fold TEST membership and manifest labels), Pack_4 support summaries, and report.md. Full run row checks: 2,439 measurements, 165,852 channel rows, 816 fold-stability rows.

The smoke command skips fold stability and OOF analysis by design. It is only a parser/cache smoke-test, not a partial estimate of final results.

Do not upload feature NPZ files, raw CSVs or predictions.csv. All EXP-008 outputs under reports/exp008_channel_informativeness*/ are local diagnostics.
