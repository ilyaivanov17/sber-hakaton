# W0050 — Shared organizer Q&A and video-conference source reconciliation (2026-12-28)

**Branch:** `research/w0050-shared-organizer-qa-provenance-20261228`  
**Base/HEAD:** `f6d2543ac5bcd68abe80ccfd03aba4c7564aa4cb`  
**Scope:** documentation/provenance reconciliation only. W0047–W0050 remain local and uncommitted; no experiment, data operation, commit, push or PR.

## 1. Provenance correction

The organizer Q&A table (rows 1–115) is a **shared multi-participant register**. It contains questions from multiple teams/participants. The row number does not establish that the MOX team or the project owner submitted a question. The table does not provide reliable per-row authorship. Project documentation must therefore never describe those rows as “the user's questions” or attribute them to the MOX team unless separately evidenced.

For MOX, retain only the organizer answers relevant to the project. Preserve the shared row numbers as source references, not ownership indicators. The existing `ORGANIZER_QUESTION_STATUS_INDEX_1-115_2026-12-27.md` remains an archive, not the MOX question list.

The meeting transcripts are a separate source layer:
- ASR fragment Q18–Q34, associated with the 21.12.2026 meeting;
- ASR fragment Q38–Q59, associated with the 25.12.2026 meeting;
- repeated/overlapping portions in the additionally supplied transcript text.

The ASR has not been independently checked against audio. Repeated questions must not be assigned new IDs. The transcript answers add operational explanation, but do not by themselves establish exact sample-level event boundaries or formal scoring rules.

## 2. Shared-table answers relevant to MOX (rows 1–17)

The following subset is incorporated into the MOX answer register. These are **common organizer answers from the shared table**, not claims that the owner personally asked these questions.

| Shared row | Organizer answer relevant to MOX | Project interpretation / boundary |
|---:|---|---|
| 1 | `air` is a full seventh target class; absence of analyte is a distinct event. | Keep 7 classes including `air`; this aligns with later answer Q42. |
| 2 | Lowest operational burden is preferred: no target calibration; next one analyte; then several analytes; synchronized pairs are least preferred because they require the most lab work. | This is an operational preference hierarchy, not the final official-scoring or calibration permission protocol. Keep strict zero-shot as the primary research baseline; treat few-shot/synchronized modes separately. |
| 3 | Cross-sensor test records are synchronized with the source training period to control common background/air impurities. | Preserve source/target pair identity for evaluation and audit only. Do not expose pairing to the strict zero-shot model or use target data for fitting. |
| 4 | Transfer capability is of interest in both directions and across domains. | Evaluate A→B and B→A separately. This does not resolve BA1/BA2 or Pack aggregation; Q55 remains open. |
| 5 | An early verbal answer permitted rented VMs/Kaggle/Colab provided the final solution was locally runnable. | **Superseded for competition execution** by the later formal Regulation: training and evaluation must be local and external services/cloud compute are prohibited. Do not use this old answer as permission for contest runs. |
| 6 | Organizer preprocessing notebook/code was internal and was not planned for distribution; teams should reproduce processing from the written description. | Do not wait for `example_run.ipynb`; document the reconstruction and unresolved parity assumptions. |
| 7 | Unpaired records may be used for source-sensor classifier training, but should not be used as transfer-test records because background impurities may differ. | Unpaired source-only training is a distinct option; primary transfer evaluation remains paired. |
| 8 | Some MOX channels can be empty because material may not be deposited on every sensor track. Channel choice is allowed, but the same channels must be used on both chips. | Preserve masks and a common channel policy across the two sides. Missing channels are not automatically corrupted files. |
| 9 | Teams choose their own train/test split. | Record split membership, time/domain logic and seeds; do not claim a centrally supplied official split. |
| 10 | BME688_H/T/P and other environmental fields are permitted as inputs. | Permission does not make BME mandatory or reliable; later video answers require missing/all-zero fallback. |
| 13 | Three thermal-cycle sections are used in the sequence purge → analyte → air. `UserLabel` identifies those semantic phases. `Cycle=1` is historical and has no special meaning in these experiments; sometimes air itself is the analyte. | Do not interpret `Cycle=1` as one of the three phase labels. Use semantic phases and inspect temperature traces; do not infer chemical class from phase. |
| 14 | Pack pair mapping confirmed: Pack_1 exp150/exp151; Pack_2 exp161/exp165; Pack_3 exp167/exp168; Pack_4 exp171/exp172. Synchronized experiments share timestamps. `curiosity-1` in `curiosity-1v17.150` is the stand name and `17` is the chip number. | Pair membership and timestamp synchrony are confirmed. This still does not deliver a verified physical sensor A/B mapping for every experiment. |
| 16 | Submission without pre-trained weights is permitted if the submitted code can fully retrain from original data. | Keep the retraining path reproducible; weights are not necessarily mandatory deliverables. |
| 17 | Early oral guidance suggested Linux (likely Ubuntu 24/26), Python ≥3.10, and minutes/tens of minutes as reasonable runtime. | The later formal Regulation supersedes this preliminary environment statement: Windows 10–11 or Ubuntu 22.04+, Python 3.11+, x64. Runtime comments are practical guidance, not a fully specified hardware limit. |

Rows 11, 12 and 15 have no answer in the supplied table. Do not fill them from inference.

## 3. Video-conference answers: what is confirmed and what remains open

The existing W0046 supplement and project-scoped answer register already capture the relevant transcript information. This reconciliation confirms the following boundaries:

- **Q40 semantics are clear:** only informative V-shaped cooling/heating sweeps are target-eligible. Gas replacement/displacement, purge transitions, non-stabilized service segments, the ~300 °C hold and short loops such as 390→295→300→390 are not target features or target-demo material. Ordinary monotonic V-sweep crossings near 300 °C remain eligible. The ~175 °C value describes a setpoint that was not always reached; it is not a universal lower cut-off.
- **Q40 implementation evidence is still absent:** the video gives no exact Timestamp start/end boundaries, no event-level mask for real CSVs, and no labelled positive/negative event examples bound to raw-file hashes. It is not a real annotation corpus.
- **BME is optional:** permitted, described as weakly informative and not part of the organizer's own MOX model. Phase differences may be investigated, but no validated humidity formula was supplied. Zero-filled/absent BME means unavailable data; fallback is required.
- **Test presentation:** the target side is provided as a whole batch per Pack, expected to be about 100 files or more, and all seven classes including air are expected. Per-file inference remains the preferred practical behavior.
- **Target-information options:** target Pack only is preferred; then target Pack plus a few labelled examples; then target Pack plus labelled synchronized examples/timestamps. These are distinct modes, not a resolved official scoring policy.
- **Calibration pairs:** when provided, synchronized pairs are separate and from the Pack being evaluated. Using pairs from another Pack may be a practical advantage. No exact count, selection policy or score exclusion rule was finalized.
- **Other confirmed operational detail:** common-frequency downsampling is allowed; Pack-local analyte suffixes must not be pooled; preprocessing/model policy should be common across Packs; damaged-file exclusion needs evidence; all Pack batches are presented separately.
- **Physics direction:** the organizer mentioned a thermospectral/physics-informed analogy based on temperature-dependent response patterns and reaction activation, but explicitly has no validated analytical model. This is a research suggestion, not a prescribed method.

## 4. Still unresolved — do not infer answers

1. Official score formula: how four Packs and both directions form BA1 and BA2; Q55 remains open.
2. Officially evaluated target-information regime: which of zero-shot, unlabelled target Pack, few-shot and synchronized calibration determines T; Q43/Q57 remain open.
3. Calibration count/selection and whether calibration examples are excluded from scored BA.
4. Exact experiment-ID → physical sensor A/B mapping and physical p1/p2/p3 aliases.
5. Q40 exact event/Timestamp boundaries and real labelled positive/negative event examples.
6. Whether the promised additional two-chip dataset was actually delivered and its permitted use; this was a promise to try, not a confirmed asset.
7. Final confirmation of certain execution details where the oral answer was preliminary.

## 5. Effect on W0048/W0049 and W0036

This source reconciliation does not change the W0048 or W0049 code and does not close Q40. W0048 validates caller-supplied annotation and thermal/time consistency; W0049 compares two supplied reviews and records disagreements/adjudication. Neither creates nor authenticates true event labels.

W0036 remains in force. No real-data preprocessing/cache build, training/inference, target access, calibration, transform fitting, Source OOF or new experiment is authorized until all gates pass. W0047 raw phase builder remains `Q40_UNVERIFIED` and `target_feature_eligible=false`.

## 6. Files updated

- `docs/ORGANIZER_OUR_ANSWERED_QA_2026-12-27.md`: source note and MOX-relevant shared rows 1–17 added without author attribution.
- `docs/ORGANIZER_CLARIFICATIONS_2026-12-18.md`: provenance corrected to shared multi-participant table.
- `docs/ORGANIZER_TRANSCRIPT_RECONCILIATION_2026-12-27.md`: source hierarchy and attribution boundaries clarified.
- `docs/W0046_ORGANIZER_TRANSCRIPT_SUPPLEMENT_2026-12-27.md`: shared-table/ASR distinction added.
- Current status, handoff, project context, work plan, AGENTS and append-only worklog updated.

No raw data, annotations, caches, checkpoints or predictions were accessed.
