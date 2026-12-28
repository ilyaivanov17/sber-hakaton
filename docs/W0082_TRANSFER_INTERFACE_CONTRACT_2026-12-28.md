# W0082 — transfer CLI/API/CSV interface contract

**Date:** 2026-12-28  
**Scope:** static interface contract for the existing 7-class transfer evaluation runner.  
**Status:** documented and checked by scripts/audit_transfer_contract.py.

## Entry point

Run from the repository root:

```bash
python scripts/run_7class_transfer_eval.py --cache-root <CACHE_ROOT> --out <NEW_OUTPUT_DIR> --mode transfer
```

Required path arguments:
- --cache-root: full cache root, Pack_* parent, or {pack} template.
- --out: new or empty output directory; non-empty output directories are rejected.

Main controls:
- --mode: both, source-cv, or transfer.
- --packs: one or more of Pack_1, Pack_2, Pack_3, Pack_4.
- --models: one or more of mlp, cnn.
- --device: auto, cpu, or cuda.
- --variants: all, primary, or source-only.
- --save-checkpoints: optional separate new/empty directory.
- Training controls: --max-epochs, --batch-size, --learning-rate, --weight-decay, --dropout, --seed, --threads.
- Input manifests/configuration: --manifest, --fold-assignments, --protocol.

## Result API

PairedTransferInferenceResult contains:
- sample_ids: target sample order.
- predicted_class_indices: CPU class indices derived from probability argmax.
- probabilities: CPU float32 matrix with shape N x 7.
- source/target sensor identifiers, Pack and plan provenance, plus training result.

Target truth is not part of PairedTransferInferenceResult. The evaluator receives the plan separately and scores only after predictions are fixed.

The probabilities are softmax outputs and are **uncalibrated**. Do not present them as calibrated confidence values.

## CSV outputs

### transfer_predictions.csv

Columns:
- run_id, pack, direction, variant, model, sample_id
- true_class, predicted_class
- probability_<class_name> for each class in the Pack's canonical seven-class order

The probability columns are present for paired transfer predictions. The source-cv predictions file intentionally has no probability columns in the current runner.

### source_cv_predictions.csv

Columns:
- run_id, pack, sensor, fold_id, test_date, model
- sample_id, true_class, predicted_class

### Other outputs

- transfer_metrics.csv / transfer_metrics.json
- source_cv_metrics.csv / source_cv_metrics.json
- transfer_summary.csv / source_cv_summary.csv
- run_config.json, cohort_counts.json, run_notes.json, report.md

## Static audit

Run:

```bash
python scripts/audit_transfer_contract.py
python scripts/audit_transfer_contract.py --json-out reports/transfer_contract_audit.json
```

The audit parses Python AST and documentation text. It checks required CLI options, the paired inference result fields, transfer/source-CV prediction CSV columns and required documentation terms. It does not import the application, read caches or sensor data, execute training/inference, or validate numerical model behavior.

Statuses:
- PASS: implementation and documented interface agree on the checked contract.
- WARNING: runtime contract is present but documentation terms are missing or stale.
- BLOCKED: required CLI/API/output contract elements are missing.
- Audit errors (unreadable inputs, syntax errors, output overwrite) exit with code 2.

This is a structural drift check, not a proof of semantic correctness or organizer compliance.
