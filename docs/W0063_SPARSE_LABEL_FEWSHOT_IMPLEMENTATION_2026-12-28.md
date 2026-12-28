# W0063 — sparse-label few-shot calibration support (synthetic-only)

**Date:** 2026-12-28  
**Stage:** 4 — few-shot calibration  
**Status:** IMPLEMENTED; AUTOMATED TESTS ADDED, EXECUTION PENDING  
**Scope:** generic legacy embedding contract; no real-data run, no Phase-Residual adapter.

## Problem

The existing M6 cosine-prototype helper required all seven classes to be present in target calibration. That is stricter than the organizer's stated allowance for few-shot calibration of one analyte or multiple analytes. The existing source-initialized head-fitting primitive can consume a sparse target label subset, but it had no high-level split/ID guard.

## Implementation

Updated \`src/torch_native/m6_fewshot.py\`:

1. \`validate_sparse_fewshot_split\`
   - permits any non-empty target calibration subset of the seven classes;
   - requires Source labels to cover all seven classes;
   - requires unique IDs and exact calibration/evaluation complement;
   - rejects calibration/evaluation overlap, unknown IDs, invalid labels and malformed label vectors.

2. \`fit_sparse_fewshot_head\`
   - validates the source and target-calibration embedding matrices and ID manifests;
   - delegates to the existing source-initialized, frozen-extractor head fit;
   - receives target calibration labels only;
   - evaluation IDs are used only for split validation; no evaluation features or labels are accepted by the API.

3. \`sparse_prototype_predict\`
   - computes seven source prototypes;
   - updates only classes represented in target calibration;
   - retains the source prototype for every class absent from the sparse calibration set;
   - combines source and target prototypes with an explicit source weight.

## Tests added

Added \`tests/torch_native/test_m6_sparse_fewshot.py\`:
- one-analyte sparse calibration split accepted;
- overlap, non-complement evaluation and missing Source class rejected;
- sparse prototypes fall back to Source for unobserved classes;
- source-initialized head trains with only one target class represented;
- API signature excludes target evaluation features and labels.

**Execution status:** tests are committed to the branch but have not yet been executed in the project repository environment. Do not treat this as a passing test result.

## Experimental boundary

No calibration budget is chosen here. Organizer Q&A permits few-shot in principle but does not specify the official number of labeled examples or the final split. Any K, class subset, repeat count, selection seed and success criterion must be frozen before an authorized experiment. This implementation does not read Target data, fit a model on real samples, score Target, or alter the production inference path.

The helper is for the existing legacy \`[N, D]\` embedding and seven-class MLP-head contract. It is not a Phase-Residual adapter. W0036 remains unchanged.
