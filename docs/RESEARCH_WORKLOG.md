

## W0082 — transfer interface contract audit (28.12.2026)

- Added scripts/audit_transfer_contract.py, a read-only static AST audit for the 7-class transfer runner, PairedTransferInferenceResult, and prediction CSV schemas.
- Checks required CLI options/choices, result dataclass fields, transfer prediction columns including dynamic per-class probability columns, source-CV prediction columns, and corresponding documentation terms.
- Reports PASS/WARNING/BLOCKED; no imports of application modules, cache reads, raw-data access, training or inference.
- Added seven synthetic tests and docs/W0082_TRANSFER_INTERFACE_CONTRACT_2026-12-28.md.
- CI pending for this iteration. No real data/model operations. W0036/W0045 remain OPEN.
