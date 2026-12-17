# Pack_4 native temperature-trace diagnostics

- Selected eligible Pack_4 measurements: **535**
- Pair/segment/selector rows: **9630**
- Independent monotonic-run candidates: **176195**
- Errors: **0**
- Timestamp tolerance for comparison only: **1.000 sec**
- Trace plots written: **12**

Each sensor selects its runs from its own full, cleaned segment. A/B timestamp matching is used only after selection to describe pair alignment and temperature differences.
The candidate-pair best-overlap columns are post-hoc diagnostics, not deployable single-sensor selectors.

## Selector summary

| Selector | Direction | Segments | Median overlap | p10 overlap | Zero overlap | Median time overlap | Median best candidate overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| med11_t005_longest | cooling | 1605 | 42.63% | 23.80% | 1.74% | 91.2% | 42.64% |
| med11_t005_longest | heating | 1605 | 31.57% | 1.30% | 8.85% | 80.8% | 35.98% |
| med11_t005_maxspan | cooling | 1605 | 42.64% | 25.33% | 0.87% | 91.0% | 42.64% |
| med11_t005_maxspan | heating | 1605 | 31.75% | 1.29% | 9.41% | 75.2% | 35.98% |
| raw_t020_longest | cooling | 1605 | 18.67% | 0.00% | 17.82% | 2.5% | 42.64% |
| raw_t020_longest | heating | 1605 | 0.00% | 0.00% | 70.65% | 0.0% | 35.98% |

## Interpretation guide

- Low selected overlap but high candidate-pair best overlap means the sensors contain alternative sweeps that could geometrically align; the current per-sensor selector may be choosing different runs.
- Low selected overlap and low candidate-pair best overlap means the problem is not explained by choosing the wrong run alone; inspect the native traces, temperature calibration, and segment semantics.
- Low temporal overlap with reasonable temperature overlap indicates a timing/phase offset between selected sweeps.
- Large temperature A-minus-B bias across matched rows indicates a sensor-scale offset; small bias with poor selected overlap points more toward run selection or phase timing.

## Trace plots

- [plots/Pack_4__Analyte_1__20261019_191139.svg](plots/Pack_4__Analyte_1__20261019_191139.svg)
- [plots/Pack_4__Analyte_1__20261019_211111.svg](plots/Pack_4__Analyte_1__20261019_211111.svg)
- [plots/Pack_4__Analyte_1__20261020_115542.svg](plots/Pack_4__Analyte_1__20261020_115542.svg)
- [plots/Pack_4__Analyte_1__20261020_171840.svg](plots/Pack_4__Analyte_1__20261020_171840.svg)
- [plots/Pack_4__Analyte_3__20261020_022947.svg](plots/Pack_4__Analyte_3__20261020_022947.svg)
- [plots/Pack_4__Analyte_3__20261021_010047.svg](plots/Pack_4__Analyte_3__20261021_010047.svg)
- [plots/Pack_4__Analyte_4__20261019_221400.svg](plots/Pack_4__Analyte_4__20261019_221400.svg)
- [plots/Pack_4__Analyte_5__20261019_190824.svg](plots/Pack_4__Analyte_5__20261019_190824.svg)
- [plots/Pack_4__Analyte_5__20261019_210710.svg](plots/Pack_4__Analyte_5__20261019_210710.svg)
- [plots/Pack_4__Analyte_5__20261019_214446.svg](plots/Pack_4__Analyte_5__20261019_214446.svg)
- [plots/Pack_4__Analyte_5__20261020_202438.svg](plots/Pack_4__Analyte_5__20261020_202438.svg)
- [plots/Pack_4__Analyte_5__20261021_113931.svg](plots/Pack_4__Analyte_5__20261021_113931.svg)
- [plots/Pack_4__Analyte_6__20261020_235319.svg](plots/Pack_4__Analyte_6__20261020_235319.svg)
- [plots/Pack_4__Analyte_6__20261021_195636.svg](plots/Pack_4__Analyte_6__20261021_195636.svg)

This is a diagnostic experiment only. It does not modify production preprocessing, feature caches, baseline metrics, or model weights.
