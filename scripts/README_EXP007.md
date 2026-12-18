# EXP-007 domain-shift audit

Run the read-only, mask-aware A/B feature comparison from the repository root:

~~~bat
py scripts\mox_exp007_domain_shift.py --max-samples 40 --out reports\exp007_domain_shift_smoke
py scripts\mox_exp007_domain_shift.py --out reports\exp007_domain_shift
~~~

Optional join with out-of-fold predictions:

~~~bat
py scripts\mox_exp007_domain_shift.py --oof-only --sample-shift reports\exp007_domain_shift\exp007_sample_shift.csv --predictions reports\exp006_embargo_00\predictions.csv --out reports\exp007_domain_shift_with_oof
~~~

Run the focused tests with:

~~~bat
py -m unittest discover -s tests -p test_exp007_domain_shift.py -v
~~~

The script reads the local feature cache and fold assignments. It does not read raw CSVs, modify preprocessing, write NPZ files, fit a model, or learn a feature transform. Keep raw NPZ tensors and pair-level diagnostic outputs local.
