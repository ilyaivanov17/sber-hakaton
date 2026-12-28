# W0079 — organizer Q&A supplement: transfer directions, prediction interface and validation data

**Answer date:** 25.12.2026  
**Recorded:** 28.12.2026  
**Source:** organizer answers supplied by the team. This document records the answers and separates explicit facts from unresolved interpretation.

## 1. Transfer directions and scoring

Organizer answer: **“Будут оцениваться переносы в оба направления.”**

- Evaluate both directions within each Pack: train on chip A and predict on chip B; then train on chip B and predict on chip A.
- Do not designate a universal sensor 1 across Packs. The two directions are symmetric evaluation cases.
- The question also asked whether BA1 on held-out files of sensor 1 is included in the score. The answer did not explicitly address this sub-question. Keep BA1 inclusion/exclusion unresolved; do not infer it from “both directions”.

## 2. Train/predict interface and outputs

Organizer accepted the proposed two-command interface:
- train: labeled files from sensor 1, sensor name, optionally unlabeled files from sensor 2 or synchronized pairs.
- predict: files from sensor 2.
- Output: CSV with file and predicted_class.

Organizer clarification: probabilities may be retained; Python function or notebook invocation is optional.

Engineering consequence:
- Keep a stable CLI as the primary reproducible interface.
- Preserve class probabilities in the prediction artifact where available, alongside the required filename and predicted class.
- Do not make a notebook or in-process Python API a mandatory submission dependency.

## 3. Evaluation file naming and segmentation

Organizer answers:
- UserLabel will be present.
- They recommend segmenting by the temperature profile rather than relying on UserLabel.
- File naming will be preserved but class labels will be omitted.

Engineering consequence:
- Never parse class identity from evaluation filenames.
- Temperature-profile segmentation should be the primary segmentation mechanism; UserLabel can be retained as an audit/reference field, not treated as the authoritative production boundary.
- The exact implementation still has to respect the separately documented service-zone and V-sweep rules (W0073).

## 4. Held-out file selection

Organizer answer: they planned to select several files arbitrarily. They asked teams to describe any sensitivity to selection details in the report/presentation.

Engineering consequence:
- Do not assume a single contiguous temporal holdout or a fixed end-of-recording block.
- Report performance and stability across file-level selection; document sensitivity to which files are selected.
- A temporal-block split may be useful as an additional robustness diagnostic, but it is not the stated organizer selection protocol and must not silently replace it.

## 5. Sampling frequency

Organizer answer: sampling will be 20 Hz or 10 Hz. Artificial decimation is permitted, but their experience is that BA is higher at 20 Hz.

Engineering consequence:
- The pipeline must accept both 10 Hz and 20 Hz input cadence.
- Preserve native cadence by default. Do not decimate to 10 Hz without a separately registered experiment and a clear reason.
- Any resampling/temperature-grid conversion must be explicit, deterministic and recorded in the experiment passport. Do not assume mixed cadence is present within a Pack unless the delivered files show it.

## 6. Additional labeled Pack dated 28.12

Organizer answer:
- The additional Pack will be labeled.
- It contains 13 classes, uses different chips, and includes substances that are very similar to one another.

What this confirms:
- This Pack is not the same seven-class, same-chip evaluation setting as the main four Packs.
- It can support a separate labeled self-check / generalization analysis, subject to the actual data and task definitions.

What remains unconfirmed:
- The answer did not explicitly say whether this Pack may be used for hyperparameter tuning, feature selection, model selection, or only a final self-check.
- Do not mix its 13-class labels into the seven-class training/evaluation taxonomy or use it for tuning until the permitted role is clarified.
- Keep results on this Pack separate from official four-Pack metrics.

## 7. Cross-Pack synchronized-pair calibration

Organizer answer to the bonus-calibration question: **“Да. Хорошо, когда калибровка выполняется заранее, но объем выборки синхронных пар небольшой.”**

This confirms that the bonus concept of using synchronized pairs from Pack A to estimate a chip difference for transfer to Pack B was positively received in the general discussion; calibration should be prepared in advance and use a small number of pairs.

Important protocol boundary:
- The later, more specific W0075 organizer answer describes the official evaluation input as one Pack with a small calibration portion and remaining unlabeled/untimestamped measurements, and does not include other Packs' synchronized pairs in that input.
- Therefore, retain cross-Pack synchronized-pair calibration as a separately documented bonus/research mode, but do not assume it is available in the official one-Pack evaluation path unless the organizers explicitly reconcile these answers in writing.
- The number and composition of pairs remain unspecified.

## 8. Open questions retained

1. Is BA1 on held-out files of sensor 1 included in the official score?
2. May the additional 13-class Pack be used for tuning/model selection, or only for final self-check?
3. Does the cross-Pack synchronized-pair bonus mode remain permitted under the later one-Pack official evaluation interface, or is it only a research/bonus demonstration?
4. What is the exact number and composition of calibration examples/pairs?
5. Are separate numeric scores expected for each operating option, and how are they aggregated?

## 9. Implementation guardrails

- Both transfer directions must be represented explicitly in evaluation metadata and experiment passports.
- Keep file, predicted_class, and optional per-class probabilities in prediction output.
- Evaluation filenames are not a label source.
- Temperature-profile segmentation is primary; UserLabel is a reference/audit field.
- Support both 10 Hz and 20 Hz; retain native cadence by default.
- Keep the 13-class additional Pack isolated from the main seven-class taxonomy until its allowed role is confirmed.
- Keep official one-Pack evaluation separate from cross-Pack synchronized-pair bonus research.
- These answers do not waive W0036/W0045 or authorize real-data operations, Target fitting, training, inference, or scoring.
