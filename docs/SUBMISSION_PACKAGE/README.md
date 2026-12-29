# Submission package — W0089 (preparation only)

**Status:** templates prepared; **no real weights, predictions, Target scores or BACC are included**. Nothing may be published/submitted without explicit owner permission. Do not commit checkpoints, raw CSV, caches or sample-level predictions.

## Files

| File | Purpose |
|---|---|
| `README.md` | this index |
| `INSTALL_GUIDE.md` | clean Python 3.12.1 install / verification |
| `INFERENCE_USAGE.md` | future model + Q40 provenance-bound inference usage |
| `REPRODUCIBILITY_GUIDE.md` | seeds/config/provenance/checkpoint integrity |
| `FINAL_REPORT_TEMPLATE.md` | final aggregate report template (metrics placeholders) |
| `SLIDES_PDF_TEMPLATE.md` | PDF 1–3 slide / extended presentation template |
| `SUBMISSION_CHECKLIST.md` | Stage D checklist and release gate |
| `CHECKPOINTS_README.md` | future checkpoint directory contract; **no fake weights** |
| `configs/example_inference_config.json` | non-secret config shape, not a trained artifact |

## Current honest status

- Q40-aware builder and exact grid mapping exist at synthetic-test level; real Q40 annotations/governance (H1) are absent.
- Protected trainer/inference/checkpoint boundary is implemented and tested on synthetic fixtures; **no real Source-only training has run**.
- Python 3.12 verification: local clean P5 venv PASS; W0085 clean-install status is reported separately; CI not claimed unless actually rerun.
- Target evaluation and official score aggregation remain blocked/unresolved.
- This package is **not** a final submission. It is a controlled scaffold for the future owner-authorized run.
