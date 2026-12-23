# Stage 2C — Cross-Sensor Clock Offset, Drift & Temporal Synchronization (Pack_2)

**Date:** 22.12.2026
**Scope:** read-only Timestamp-only research on all 415 Pack_2 pairs; no raw timestamp correction, no interpolation, no cache/ADC/production/Stage2A/Stage2B modifications; no commit/push.
**Script:** [scripts/audit_stage2c_clock_alignment.py](../scripts/audit_stage2c_clock_alignment.py)
**Artifacts:** `artifacts/adc_policy_audit_fast_20261222_run01/clock_alignment_audit/`
**Inputs:** Stage 2A pair summary, Stage 2B diagnostic artifacts, measurement manifest, Q14 clarification; SHA-256 in `inputs_hashes.json`.

## Verdict: **WARN**

Temporal synchronization is **not exact identity at raw millisecond level** (0/415 full; Stage 2B), but a **monotonic one-to-one temporal alignment is feasible for all 415 pairs** after accounting for a small per-pair clock phase/offset: **760,519 timestamps aligned**, mean match coverage 99.9% of the smaller series (min **95.16%**), and typical residual is **~1.1 ms** against a **100 ms** sampling interval. However, the offset is **not one global constant**: per-pair median offsets range **−49…+49 ms**, 22 pairs have constant-offset residual >5 ms (15 >10 ms), 34 pairs show offset change >10 ms, and 19 pairs show |drift| >100 ppm (some crossing the ±50 ms half-cadence boundary). Cadence is compatible at the median (100 ms both), but B's cadence has ±10 ms jitter and A has 3 long gaps (>150 ms). Therefore: **WARN**, with a usable research alignment method and explicit instability/ambiguity limits.

---

## 1. Method

- Streaming read of **Timestamp only** from the 830 Pack_2 raw files; integer Unix ms; exact values; no rounding, shift, interpolation or raw modification.
- Unique exact timestamps per sensor; intervals between consecutive unique timestamps.
- Cadence: pooled intervals; median/p10/p90/min/max; modal fraction; fraction exactly 100 ms; fraction 90/110 ms; long gaps >150 ms.
- **One-to-one temporal alignment:** greedy maximum-cardinality monotonic matching, requiring `|t_B − t_A| ≤ 50 ms`; each A matched to at most one B and each B to at most one A; order preserved; earlier ambiguous timestamp skipped. No many-to-one matching.
- **Why 50 ms:** common median cadence is 100 ms; half-cadence is the theoretical ambiguity boundary (a residual of 50 ms is equally close to an adjacent 100 ms sample). This is a **cadence-derived research bound**, not a production tolerance; exact timestamp equality is tested separately at zero tolerance.
- Offset: `t_B − t_A` on aligned pairs: median/mean/p10/p90/min/max, start/mid/end, change = end−start.
- Clock model: `t_B = alpha + beta · t_A` per pair (OLS); `drift ppm = (beta−1)·1e6`; raw residuals under constant-offset and affine models are reported. Regression fit is **not** treated as proof of synchronization.
- Equal-count index-to-index offsets saved only as diagnostics; not used as the primary offset because edge/tail sample shifts and missing groups make index identity invalid for a subset.
- Representative pairs: top 3 Stage 2B exact-overlap pairs, first 3 sorted zero-overlap pairs, plus the two largest residual and two largest offset-change pairs.

## 2. Sampling cadence

| Sensor | Intervals | Median | p10 / p90 | Mean | Min–max | Exactly 100 ms | 90/110 ms | Long gaps >150 ms |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| A | 760,976 | **100 ms** | 100 / 100 ms | 100.001 ms | 68–220 ms | **95.70%** | 0.0008% | **3** (159, 200, 220 ms) |
| B | 760,872 | **100 ms** | 100 / 100 ms | 100.000 ms | 79–121 ms | **88.85%** | **6.82%** (90/110 ms) | **0** |

- Cadence is **compatible at the 100 ms nominal rate**; both have median/p10/p90 = 100 ms.
- A is mostly 99–101 ms with 3 long gaps; B has systematic **±10 ms jitter** (90/110 ms pairs) and no long gaps >150 ms.
- Unique timestamp counts per file: A mean 1,834.68 (1,826–1,888); B mean 1,834.43 (1,826–1,887). Count differences: **287 pairs equal**, **128 pairs differ by exactly 1** (116 A-extra, 12 B-extra); no count difference >1.

## 3. Offset and one-to-one alignment

### Alignment coverage (all 415 pairs)

| Metric | Result |
|---|---:|
| Matched timestamp pairs | **760,519** |
| Unmatched A / B | 872 / 768 |
| Unmatched leading / trailing / interior | 59 / 156 / 1,425 |
| Mean match fraction of smaller series | **99.90%** |
| Minimum match fraction | **95.16%** |
| Pairs with no unmatched points | **236/415** |
| Pairs with ≥95% matched | **415/415** |
| Pairs with <99% matched | 13/415 |

Alignment is monotonic and one-to-one; unmatched points are mostly interior skips/edge cases from half-cadence or phase transitions, not multi-mapping. No interpolation is used.

### Offset distribution over 415 pairs (time-aligned)

| Statistic | Offset median per pair (ms) | Offset change end−start (ms) | Drift (ppm) |
|---|---:|---:|---:|
| Median | **+5.0** | **−1.0** | **+3.8** |
| Mean | +3.0 | −1.0 | +1.1 |
| p10 | −21.0 | −5.0 | −16.1 |
| p90 | +23.6 | +4.0 | +21.3 |
| Min / max | −49 / +49 | −89 / +96 | −750 / +631 |

- Typical per-pair offset is **small (median 5 ms, p10 −21 ms, p90 +24 ms)**; it is **pair-specific**, not one global constant.
- **381/415** pairs have |offset change| ≤10 ms; **34/415** change >10 ms (max ±96 ms).
- **393/415** pairs have mean residual ≤5 ms; **22/415** >5 ms; **15/415** >10 ms.
- **381/415** pairs have |drift| ≤50 ppm; **19/415** >100 ppm; 4 >500 ppm.
- There is no evidence that all pairs share one stable offset; there is strong evidence that most pairs have a small, approximately stable offset, with a minority showing real drift/phase problems.

### Residuals (raw, not hidden by regression)

| Residual metric (per pair mean of abs values) | Constant-offset model | Affine clock model |
|---|---:|---:|
| Median | **1.11 ms** | 1.14 ms |
| Mean | 2.21 ms | 1.94 ms |
| p10 / p90 | 0.90 / 2.61 ms | 0.97 / 1.33 ms |
| Min / max | 0.66 / 45.80 ms | 0.64 / 28.70 ms |

- Affine fit reduces mean residual modestly (2.21 → 1.94 ms) and the p90 of mean residuals (2.61 → 1.33 ms), but does **not** remove the main instability in the worst pairs; median residual is essentially unchanged.
- The residual distribution is the direct evidence; regression fit alone was not used to claim synchronization.

### Equal-count index-to-index diagnostic (not primary)

For the 287 equal-count pairs, raw index-to-index offsets are often small but **not always**: 40 pairs have |median index offset| >50 ms (up to −209 ms), because one recorder starts/ends with different edge samples or has a missing/extra group. These are **acquisition-timing/edge-coverage shifts**, not constant clock offsets. This is why Stage 2C uses temporal one-to-one alignment rather than blind index identity.

## 4. Representative pairs

| Group | Sample | n A/B | Matched | Unmatched A/B | Offset med (ms) | Start/end offset (ms) | Drift (ppm) | Residual mean abs (ms) | Exact matched |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| high exact overlap | `Pack_2__Analyte_4__20261012_231845` | 1833/1833 | 1833 | 0/0 | 0 | 0 / −1 | +3.2 | 0.9 | 1,022 |
| high exact overlap | `Pack_2__Analyte_1__20261012_232839` | 1834/1834 | 1834 | 0/0 | 0 | 1 / −2 | +3.7 | 0.9 | 1,006 |
| high exact overlap | `Pack_2__Analyte_5__20261012_231529` | 1828/1828 | 1828 | 0/0 | 0 | 1 / 1 | +1.3 | 0.9 | 981 |
| zero exact overlap | `Pack_2__Analyte_1__20261012_124921` | 1832/1832 | 1832 | 0/0 | −33 | −30 / −33 | −10.4 | 1.0 | 0 |
| zero exact overlap | `Pack_2__Analyte_1__20261012_130510` | 1830/1830 | 1791 | 39/39 | +44 | +46 / +43 | −0.1 | 3.2 | 0 |
| zero exact overlap | `Pack_2__Analyte_1__20261012_131149` | 1830/1830 | 1823 | 7/7 | +37 | +40 / −25 | −356.6 | 15.0 | 0 |
| largest residual | `Pack_2__air__20261012_134411` | 1832/1831 | 1816 | 16/15 | −42.5 | +44 / −45 | −749.7 | 45.8 | 0 |
| largest residual | `Pack_2__Analyte_1__20261012_191232` | 1832/1832 | 1772 | 60/60 | +43 | −42 / +40 | +630.5 | 37.5 | 0 |
| largest offset change | `Pack_2__Analyte_3__20261012_202157` | 1833/1833 | 1782 | 51/51 | +49 | −50 / +46 | +295.0 | 21.4 | 0 |
| largest offset change | `Pack_2__air__20261012_145207` | 1835/1835 | 1807 | 28/28 | +48 | −49 / +45 | +242.3 | 14.0 | 0 |

**Interpretation of the extremes:** `134411` and `191232` cross near the ±50 ms half-cadence boundary; their nearest sample correspondence switches index mid-run, producing high residual and apparent large drift. `130510` is not a large drift: the true phase is near −54 ms (just past half-cadence), so the 50 ms-bounded one-to-one alignment selects the +46 ms branch and leaves 39/39 edge/ambiguous points unmatched. These are exactly the **half-cadence ambiguity** cases; they explain most of the high-residual/high-drift tail. High exact-overlap pairs have near-zero offsets (0–1 ms); zero exact-overlap pairs can still have small offsets (e.g. −33 ms) or near-half-cadence phase (e.g. +44/+37 ms).

### Class-level summary

| Class | Pairs | Median offset (ms) | Median \|offset\| (ms) | Median residual mean abs (ms) | Median drift (ppm) | Mean match fraction | Residual ≤5 ms | Drift ≤50 ppm | Exact-overlap pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| air | 67 | +6.0 | 12.0 | 1.14 | +3.72 | 0.9975 | 60 | 61 | 16 |
| Analyte_1 | 52 | +5.0 | 6.0 | 1.08 | +4.48 | 0.9985 | 49 | 46 | 13 |
| Analyte_2 | 72 | +1.5 | 10.5 | 1.08 | +4.60 | 0.9999 | 70 | 66 | 20 |
| Analyte_3 | 55 | +5.0 | 9.0 | 1.17 | +4.09 | 0.9991 | 51 | 51 | 20 |
| Analyte_4 | 61 | +5.0 | 10.0 | 1.09 | +3.18 | 0.9998 | 59 | 54 | 22 |
| Analyte_5 | 46 | +6.0 | 11.0 | 1.15 | +5.52 | 0.9982 | 42 | 43 | 8 |
| Analyte_6 | 62 | +4.5 | 10.0 | 1.10 | +2.82 | 0.9997 | 62 | 60 | 18 |

Class is not the driver of clock behavior: offsets, residuals and drift are similar across classes (Analyte_5 has slightly higher drift/median offset; no class is an outlier). The exact-overlap count variation follows pair-specific phase/offset, not class.

## 5. Answers to the eight final questions

1. **Is the A/B offset approximately constant?**
   **Mostly per-pair, but not universally and not a single global constant.** Per-pair median offsets range −49…+49 ms; 381/415 have |offset change| ≤10 ms; 393/415 have mean residual ≤5 ms. However, 34/415 change >10 ms and 22/415 have residual >5 ms (15 >10 ms). The offset is a small pair-specific sampling-phase/clock offset for most pairs, with a drifting/ambiguous minority.

2. **Is there drift?**
   **Small in most pairs, material in a minority.** Median affine drift is +3.8 ppm (p90 +21.3 ppm); 381/415 pairs are within ±50 ppm. But 19/415 exceed 100 ppm, 4 exceed 500 ppm, and offset change reaches +96/−89 ms. The extremes are explained by phase crossing the ±50 ms half-cadence boundary, not by one uniform linear clock error.

3. **How well does sampling cadence match?**
   **Very closely at the nominal rate:** both sensors have median/p10/p90 = **100 ms** and mean ≈100.00 ms. A is 95.7% exactly 100 ms with 3 long gaps (159/200/220 ms); B is 88.8% exactly 100 ms with 6.8% 90/110 ms jitter and no gaps >150 ms. Cadence is compatible, but B has more short-interval jitter and A has rare missed groups.

4. **What is the typical matching error in milliseconds?**
   With the cadence-derived one-to-one temporal alignment, the median per-pair mean absolute residual is **1.11 ms** (p10 0.90, p90 2.61 ms); affine median 1.14 ms. For the 22 unstable pairs, mean absolute residual is 5–45.8 ms. Stage 2B's unrestricted nearest-offset median was 10 ms; that is a nearest-neighbor diagnostic, not the one-to-one alignment residual. Exact raw timestamp identity has **0 full pairs**.

5. **How large is this error relative to the sampling interval?**
   Typical one-to-one residual **1.1 ms ≈ 1.1% of the 100 ms sampling interval** (p90 pair mean 2.6 ms ≈ 2.6%); typical per-pair offset 5 ms ≈ 5% (p10–p90 −21…+24 ms ≈ −21…+24%). For unstable pairs error reaches 5–46 ms (5–46% of interval), and ±50 ms is the half-cadence ambiguity limit. Offsets are small relative to the sampling interval for most pairs, but near-half-cadence pairs are inherently ambiguous.

6. **Can one-to-one temporal alignment be restored without interpolation?**
   **Yes for research purposes, with limits.** A monotonic one-to-one alignment exists for all 415 pairs using only timestamps and a ±50 ms cadence-derived bound: 760,519 matched points, mean coverage 99.9%, minimum 95.16%; 236 pairs fully matched, 179 partial; unmatched 1,640 (59 leading, 156 trailing, 1,425 interior). No rounding, shift, interpolation or many-to-one mapping was applied. Exact timestamp identity cannot be restored (0 full); near-half-cadence pairs can be ambiguous, and edge/missing groups require unmatched points.

7. **How justified is using paired temperature comparisons for further research?**
   **Justified only as a separate, explicitly aligned research analysis, not as exact-timestamp evidence.** Stage 2A's exact matched-temperature comparison uses only 22,537 timestamps (117 partial pairs; 0 full); it is valid for what it computes but is not the whole cohort. The cadence-bounded one-to-one alignment yields 760,519 matched timestamp pairs with median residual ≈1.1 ms and can support paired temperature analysis for most pairs, provided: (a) the ±50 ms half-cadence ambiguity and 22 unstable pairs are reported/stratified; (b) residual-aligned timestamps are not presented as Q14 exact-equality matches; (c) no interpolation is used and no raw timestamp is modified. It is not grounds for a production protocol change.

8. **How should Q14 be interpreted given actual timestamp behaviour?**
   Q14's literal wording ("identical timestamps") is **not met at raw millisecond identity** (Stage 2B FAIL: 0 full, 117 partial, 298 none). The actual data show **synchronized acquisition on the same 100 ms schedule with pair-specific sub-cadence phase offsets and some drift/jitter**; physical acquisition synchronization is plausible, but exact timestamp identity is not a property of these files. Q14 should be read as "same synchronized acquisition window/schedule," with the literal ms mismatch documented; it must not be used to claim exact timestamp equality or zero-offset pairing.

## 6. GO / WARN / FAIL and limitations

- **Verdict: WARN.** Cadence aligned at 100 ms; small offsets and low residuals for most pairs; a monotonic one-to-one temporal alignment method exists for all 415 pairs (≥95.16% coverage). But offsets vary by pair, B has ±10 ms cadence jitter, A has rare gaps, 128 pairs differ by one timestamp, 179 pairs have unmatched edge/tail/interior points, 22 pairs have residual >5 ms, 19 pairs show |drift| >100 ppm, and some pairs cross the ±50 ms half-cadence ambiguity boundary. Not PASS; not FAIL (reliable alignment is confirmed for most pairs and all pairs have ≥95% coverage within the cadence bound).
- **No production, competition protocol, raw timestamp, cache, ADC policy, Stage2A/2B artifact, P1–P5/M12/M13 change.** All timestamps remain unmodified; the 50 ms alignment is a research calculation only.
- **Limitations:** one-to-one matching is greedy with a cadence-derived ±50 ms bound; near-boundary and drifting pairs are ambiguous; OLS drift is descriptive and not proof; half-cadence ambiguity cannot be resolved from timestamps alone; no interpolation; no raw timestamp correction; Phase/temperature values were not re-audited here.
- **Artifacts:** `clock_alignment_summary.json`, `per_pair_clock_diagnostics.csv`, `cadence_summary.csv`, `class_summary.csv`, `representative_offset_series.csv`, `representative/representative_pairs.csv`, `representative/raw_timestamp_examples.csv`, `inputs_hashes.json`. Run completed in ~21 s; `py_compile` OK.
