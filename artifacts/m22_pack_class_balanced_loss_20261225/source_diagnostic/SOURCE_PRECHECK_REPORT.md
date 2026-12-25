# M22 source-only Pack×class balance precheck

**Status:** PASS — design diagnostics only; no M22 implementation or training.
**Target:** no target features, statistics or labels accessed.
**Production:** unchanged.

## Purpose

Check the fixed square-root Pack×class loss-weight formula against the actual M13 source pools and every training partition in the unchanged nested source protocol before registering M22. No model was fitted and no prediction metrics were consulted for weight selection.

## Source Pack contribution

| Direction | Pack | Unweighted sample share | Alpha=0.5 weighted objective share |
|---|---|---:|---:|
| A→B | Pack_1 | 29.05% | 27.39% |
| A→B | Pack_2 | 15.20% | 19.79% |
| A→B | Pack_3 | 37.55% | 31.16% |
| A→B | Pack_4 | 18.21% | 21.66% |
| B→A | Pack_1 | 27.83% | 26.72% |
| B→A | Pack_2 | 14.57% | 19.30% |
| B→A | Pack_3 | 35.94% | 30.39% |
| B→A | Pack_4 | 21.66% | 23.59% |

## Training-partition audit

- Outer TRAIN partitions audited: 24.
- Inner TRAIN partitions audited: 72.
- Total partitions: 96.
- All seven canonical classes occur in every TRAIN partition.
- Four inner TRAIN partitions have some absent Pack×class cells because a complete Pack is held in that inner fold's validation groups; the loss formula uses active Packs per class from that TRAIN partition only.
- Minimum active Packs per class: 3.
- Minimum non-empty Pack×class support: 4 samples.
- Maximum sample-weight max/min ratio under alpha=0.5: 6.237129.
- Minimum sample-weight max/min ratio: 1.544475.
- Maximum spread in total class weight mass across classes/partitions: 1.137e-13.
- Per-partition assertions confirm mean sample weight = 1 and total weight mass per class = N/7.

## Formula fixed in the preregistration

w_i = (N/7) * n_pack,class(i)^(-1/2) / sum_{q in active_Packs(class_i)} sqrt(n_q,class_i)

Each source TRAIN partition recomputes these weights from its own labels and Pack group metadata. Inner validation and outer TEST records do not enter the weight calculation. Pack is never passed to the predictive model as a feature.

Exact equal-cell weighting (alpha=1) was rejected before implementation: its observed max/min sample-weight ratio reached 31.25 because some nested inner TRAIN partitions have absent Pack×class cells. The fixed alpha=0.5 reduces the maximum ratio to 6.237; no alpha sweep is allowed.

## Decision

Precheck PASS. This supports preregistration of one M22 weighted-loss hypothesis; it does not demonstrate a performance gain. The next step is isolated implementation and unit tests, then a bounded source-only smoke. Full nested Source CV remains blocked until those checks pass.

## Reproducibility

- Script: scripts/analyze_m22_pack_class_balance.py.
- Summary: artifacts/m22_pack_class_balanced_loss_20261225/source_diagnostic/source_pack_class_balance_summary.json.
- Input hashes are embedded in that summary.

### SHA-256

- m22_config: 71aefd4b115956b33570e5c36b4d69be31ae2e1d6e3acb5070d8899d6cbf4fcf
- m22_experiment_note: 97d7408a89b6050ffe922b303c7e508068d4e2ea2fbe0e0f298bda968bdfd7a7
- m22_precheck_script: 10eac77024476a84b8d660415ced5571b0b5049165afa908a0b45090e8ccba76
- source_pack_class_balance_summary: bc8608ff63d2d88cbc83a87d651ad79035fbcbdff68c7467464e4d4bcd62e220
- source_pack_class_counts: 9e584ed4b1a85691aa98d1c5c122250f812e2e7b3f179f445f7166c5fdc84342
- training_partition_weight_envelope: e30f50c6bafba1f998a6c833ba137605e98a40c574ddc4e9bfe185120c574814
- M18_humidity_features: ca49401f26f41242bf5f70202af1e1fc41bdc0858f58993774f7a0bea3ea0422
