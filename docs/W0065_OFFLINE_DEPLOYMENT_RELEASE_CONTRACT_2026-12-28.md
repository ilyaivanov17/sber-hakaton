# W0065 — hash-verified offline deployment and release contract

**Date:** 2026-12-28  
**Stage:** 6 — finalization  
**Status:** IMPLEMENTED; 7/7 REPOSITORY TESTS PASS; SYNTHETIC CLI SMOKE PASS  
**Branch:** research/w0052-six-stage-training-roadmap-20261228

## Objective

Provide a reusable offline inference entry point for the existing baseline checkpoint format, with explicit task identity, artifact integrity verification and a repeatable latency measurement helper.

## Added implementation

File: \`src/torch_native/deployment.py\`

- \`sha256_file\`: streaming SHA-256 for regular non-symlink artifacts.
- \`build_release_manifest\`: atomic JSON release manifest containing Pack, class order, sensor, preprocessing version, Python/PyTorch/platform fingerprint, artifact relative/absolute paths, sizes and SHA-256 digests. Refuses overwrite by default.
- \`verify_release_manifest\`: exact schema, task identity, runtime fingerprint, file type, size and digest validation. Rejects tampering and missing artifacts.
- \`load_offline_predictor\`: verifies the release manifest first, then delegates safe \`weights_only=True\` checkpoint loading and mandatory Pack/class/sensor/preprocessing identity checks to the existing checkpoint loader.
- \`OfflinePredictor.predict\`: label-free inference through the existing frozen-normalizer/checkpoint inference path.
- \`benchmark_offline_predictor\`: warm-up plus repeated latency measurements; reports median/p95/min/max and batch size. Reports peak allocated CUDA memory only on CUDA; CPU memory is explicitly \`None\`, not fabricated.

The release manifest is a provenance/integrity envelope, not a signature or proof of trusted origin. SHA-256 detects accidental or post-manifest changes but does not authenticate who produced an artifact. Runtime fingerprint is descriptive; it does not replace a locked dependency file or a clean-environment reproduction.

## Tests added

File: \`tests/torch_native/test_deployment.py\`

Seven synthetic tests cover:
1. manifest digest/size/runtime verification;
2. stable checkpoint round-trip predictions;
3. artifact tamper rejection;
4. task identity mismatch rejection;
5. refusal to load a checkpoint not listed in the manifest;
6. latency report schema and honest CPU-memory reporting;
7. manifest overwrite refusal.

**Execution status:** all seven repository tests passed in the isolated PR clone under Python 3.12.1 / PyTorch 2.16.0+cpu. The release CLI was also smoke-tested with a synthetic checkpoint payload: manifest creation and subsequent SHA-256/task-identity verification both passed. This validates the manifest workflow, not an actual competition checkpoint or clean-machine deployment.

## Existing capabilities reused

- Versioned checkpoint schema and safe \`weights_only=True\` load.
- Atomic checkpoint save and overwrite refusal.
- Pack/class-order/sensor/preprocessing identity checks.
- Frozen Source-trained normalizer.
- Label-free prediction with required feature masks for mask-aware models.
- Existing seven-class baseline MLP/CNN architectures.

## Explicit scope limits

This release API currently wraps the existing baseline \`[N,36,100]\` checkpoint contract. It does not load Phase-Residual checkpoints, enforce Q40 provenance, implement M1/M2/M3/M4/M5 adaptation, package a preprocessing executable, or certify an official competition submission. It does not read Target labels or fit anything during inference.

No real Source/Target data, caches, labels, predictions, calibration or model fitting were used. W0036 remains unchanged. Phase-Residual competition inference remains blocked by the unresolved Q40 provenance integration and authorization gates.

## Remaining Stage 6 work

- Execute the new tests and the existing checkpoint/inference regression suites in the clean project environment.
- Add a pinned dependency lock / environment reproduction instructions.
- Exercise the release API on a clean offline machine using only a synthetic fixture.
- Measure real deployment latency and memory only after an authorized model/protocol is selected; keep synthetic smoke measurements clearly separated.
- Add a Phase-Residual release adapter only after Q40 provenance is independently validated and W0036/W0045 explicitly permit it.
- Produce model card, artifact manifest and 1–3 slide report after a candidate is selected and authorized evaluation is complete.


## Command-line entry point

Added \`scripts/build_offline_release.py\` to create the release manifest for a baseline checkpoint. It requires checkpoint path, manifest path, Pack, sensor and preprocessing version; class order is derived from the canonical seven-class ontology. Existing manifests are protected from overwrite unless \`--overwrite\` is supplied.

Example:

\`\`\`bash
python -m scripts.build_offline_release \\
  --checkpoint artifacts/model.pt \\
  --manifest artifacts/release.json \\
  --pack Pack_1 --sensor A \\
  --preprocessing-version baseline-v1
\`\`\`


## W0066 validation follow-up

The full unit suite (excluding the unrelated stale EXP-025 test module documented in W0066) includes the seven deployment tests and passes. \`python -m compileall -q src scripts\` passed. The CLI smoke test used only a temporary synthetic byte payload; the generated manifest was verified and both temporary files were removed. No real model artifact or sensor data was used.


## W0068 amendment — inference adapters

\`OfflinePredictor\` now exposes probability-bearing baseline inference and an adapter for an already-fitted sparse few-shot linear head. Both return the common \`ProbabilityPrediction\` contract with explicit sample IDs and physical inference sensor. The original class-index \`predict\` API remains unchanged.

**Packaging limitation:** release manifest serialization/loading still includes the baseline checkpoint only. A few-shot head can be applied in-process but is not yet a release artifact bound to the base checkpoint hash and calibration roster digest. Ensemble fusion is available as a separate pure inference function and requires externally frozen weights. No Phase-Residual/Q40 support.


## W0069 amendment — sparse few-shot release packaging

The W0068 packaging limitation is now addressed by W0069. A sparse few-shot linear head can be serialized as a separate artifact bound to the exact base checkpoint SHA-256, Pack/class order/source sensor/preprocessing, inference sensor and non-identifying calibration roster digest. The release manifest can include both checkpoint and head; \`OfflinePredictor.load_fewshot_head\` verifies the manifest artifact and rechecks the checkpoint/task/sensor binding before use.

The artifact does not store raw calibration IDs or labels. The serializer cannot independently authenticate the fitting lineage; the caller must preserve the association between the fitted head, base checkpoint and calibration roster.
