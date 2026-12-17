# Joint direction-run diagnostic

## Run status

- Paired measurements selected: **571** (535 Pack_4 + 12 controls per Pack_1–3)
- Candidate rows: **51,390**
- Pair-level errors: **0**
- Timestamp tolerance: **1.000 sec**
- Script compilation: passed
- Production preprocessing: unchanged

## Main result

Independent window selection with `ind_med11_t005` gives good temperature-range overlap on the selected Pack_1–3 controls (about 81–95% median), but remains weak on Pack_4:

| Pack_4 direction | Median overlap | p10 | Zero-overlap |
|---|---:|---:|---:|
| Cooling | 42.63% | 23.80% | 1.74% |
| Heating | 31.56% | 1.30% | 8.97% |

The weakness is consistent across the three segment groups (аналит, воздух, продувка). The independent max-span variant does not materially improve it.

The paired `mean_med11_t005` reference reaches 92.50% cooling / 93.68% heating median overlap in Pack_4, but it uses both sensors' aligned temperature traces and is not a single-sensor preprocessing rule.

**Interpretation:** this is a segmentation/temperature-range diagnostic, not a classifier experiment. Do not change the production pipeline or baseline based on this report alone.

Detailed interpretation and next steps: [review_2026-12-18.md](review_2026-12-18.md).
