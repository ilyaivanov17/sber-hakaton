# EXP-009 — train-only channel ablation

Compares the unchanged 3,600-feature baseline with per-fold train_top2 and train_all_scored subsets. Channel selection is recomputed from labeled TRAIN samples on the source sensor only; selected channel IDs are applied to target TEST. Each phase validity mask is retained.

See experiments/exp009_train_only_channel_ablation.md for the protocol and interpretation limits.

Windows CMD, from repository root:

    py -m py_compile scripts\mox_exp009_channel_ablation.py tests\test_exp009_channel_ablation.py
    py -m unittest discover -s tests -p test_exp009_channel_ablation.py -v
    py scripts\mox_exp009_channel_ablation.py --max-folds 1 --out reports\exp009_channel_ablation_smoke
    py scripts\mox_exp009_channel_ablation.py --out reports\exp009_channel_ablation

The default full run checks baseline_full against the stored EXP-001 fold metrics. Outputs remain local; do not commit predictions, NPZ or raw source data.