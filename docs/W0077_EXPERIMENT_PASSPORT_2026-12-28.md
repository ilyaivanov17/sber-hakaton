# W0077 — experiment passport registration

**Scope:** create-only registration metadata; no experiment execution or production integration.

## Run

\`\`\`powershell
python scripts/register_experiment.py --experiment-id EXP-XXX --method M0 --pack Pack1 --data-root <DATA_ROOT> --input <relative-file-or-directory> --config <EXPERIMENT_CONFIG.json> --seed 42 --split-id <SPLIT_ID> --output <REPORT_ROOT>/EXP-XXX.json
\`\`\`

Repeat \`--input\` for additional files/directories. Inputs must resolve inside \`--data-root\`; symlinks are rejected. The output must be outside the data root and must not exist already.

The manifest records experiment ID, M0–M5 method, Pack, seed, split identifier, SHA-256 of the original JSON config, sanitized config values, per-input relative path/size/SHA-256, Git commit and dirty status, Python/platform, and selected installed package versions. Secret-like config keys are redacted from displayed values while the original config hash is retained.

Status is always \`REGISTERED_NOT_EXECUTED\`. This is not a runner, not a result record, and not an authorization to access Target or bypass W0036/W0045. Dirty-tree status is recorded but uncommitted changes are not snapshotted. Use a clean, committed revision for a fully reproducible run.

Synthetic tests only. No real Pack or model is accessed.
