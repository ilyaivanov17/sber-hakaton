

## W0082 — transfer interface contract audit

- Added scripts/audit_transfer_contract.py and tests/test_transfer_contract_audit.py.
- Added docs/W0082_TRANSFER_INTERFACE_CONTRACT_2026-12-28.md.
- Static AST audit checks CLI flags/choices, PairedTransferInferenceResult fields, transfer_predictions.csv (including probability_<class>) and source_cv_predictions.csv columns, and documentation references.
- Synthetic tests: seven added. CI pending at commit creation. No real data/cache/training/inference/evaluation. W0036/W0045 remain OPEN.
