# EXP-013 — PyTorch source-only top-2 channel selection

- Metric rows: **48**
- Fold errors: **0**
- Input: reconstructed local 36×100 features; 2 selected signal channels per phase plus one mask per phase.
- Active feature count: **600** (out of the 3,600-position tensor; unused signal rows are zeroed).
- Channel selector: class-median range divided by median within-class IQR.
- Selection scope: source-sensor TRAIN only; re-fitted inside every inner TRAIN split.
- Loss: same class-weighted cross entropy as EXP-012.
- Outer TEST: inference and evaluation only; no target TRAIN measurements are loaded.

## Balanced accuracy

| Pack | Direction | Folds | Mean BA | SD BA |
|---|---|---:|---:|---:|
| Pack_1 | A_to_A | 3 | 0.3292 | 0.0480 |
| Pack_1 | A_to_B | 3 | 0.1982 | 0.0658 |
| Pack_1 | B_to_A | 3 | 0.2547 | 0.0249 |
| Pack_1 | B_to_B | 3 | 0.2696 | 0.0643 |
| Pack_2 | A_to_A | 2 | 0.2790 | 0.0148 |
| Pack_2 | A_to_B | 2 | 0.1729 | 0.0087 |
| Pack_2 | B_to_A | 2 | 0.2003 | 0.0388 |
| Pack_2 | B_to_B | 2 | 0.2981 | 0.0075 |
| Pack_3 | A_to_A | 4 | 0.4471 | 0.1158 |
| Pack_3 | A_to_B | 4 | 0.2581 | 0.0568 |
| Pack_3 | B_to_A | 4 | 0.2092 | 0.0181 |
| Pack_3 | B_to_B | 4 | 0.4776 | 0.0648 |
| Pack_4 | A_to_A | 3 | 0.2046 | 0.0193 |
| Pack_4 | A_to_B | 3 | 0.1865 | 0.0523 |
| Pack_4 | B_to_A | 3 | 0.1641 | 0.0056 |
| Pack_4 | B_to_B | 3 | 0.3323 | 0.0414 |

## Interpretation limits

- Compare against EXP-012 on the exact same outer folds and directions.
- A_to_B/B_to_A are transfer results; A_to_A/B_to_B are diagnostic controls.
- Only 2–4 outer dates exist per Pack, so fold means are uncertain.
- This remains exploratory until the reconstructed preprocessing is compared with the organizers' original notebook.
- Do not upload predictions, raw data, feature caches, or checkpoints.
