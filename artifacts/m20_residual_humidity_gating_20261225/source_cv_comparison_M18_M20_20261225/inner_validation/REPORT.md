# M18 vs M20 nested inner-validation diagnostic

**Status:** COMPLETE — existing source inner-validation results only; no training or tuning.

- Paired inner rows: 216 (216/model); exact keys and validation-group assignments match.
- Paired outer run/seed groups: 72 (72), each with three inner folds.
- Mean best inner validation BACC: M18 0.610834; M20 0.618851; delta +0.008017.
- Inner-fold BACC deltas: {'positive': 140, 'negative': 76, 'tie': 0}.
- Mean of three inner folds per outer run/seed: {'positive': 57, 'negative': 15, 'tie': 0}.
- Matched inner-vs-outer delta correlation: Pearson 0.1780; Spearman 0.2298.

Interpretation: inner metrics were used by the original epoch-selection protocol, so this is not an independent validation set. The correlation is descriptive and cannot justify post-hoc tuning. Use it only to understand consistency between the already-frozen inner and outer source results.

Outputs: inner_fold_comparison.csv, outer_run_inner_validation_comparison.csv, inner_validation_aggregate.csv, inner_validation_summary.json.
