## W0085 — read-only synthetic feature diagnostics (28.12.2026)

- Added src/torch_native/feature_diagnostics.py with immutable diagnostic records and JSON-serializable feature_diagnostics_v1 report.
- Checks X[36,100], M_feature[2,17,100], dtype, finiteness, device agreement, shared temperature support, and channel-mask consistency.
- Computes support counts/fractions and descriptive statistics per cooling/heating × R1..R17 channel using only valid positions.
- Reports no-support, low-support, and constant channels as warnings; malformed tensors, non-finite values, mask-outside-shared-support and nonzero masked sentinels as invalid.
- Added nine synthetic tests, including no-mutation and serialization.
- W0084 CI run 52294581677 passed on Ubuntu, Windows, and aggregate report job; all three artifacts uploaded.
- W0085 CI pending. No real data/cache/model/experiment operation. W0036/W0045 remain OPEN.
