# Face specification — version 0.3 research handoff

## Existing model contract
Input tensors `a, q`: [batch, 16, 6]; order AU4, AU6, AU7, AU9, AU10, AU43. Intensities 0–5 for first five; AU43 0/1 reference, estimated probability/proxy only if appropriately documented/calibrated. q in [0,1], zero means unavailable; zero intensity is not missing. Mask unavailable values consistently for every model. Legacy GRU does not internally mask; data generator zero-fills. Target: PSPI of last frame, theoretical range 0–16; dataset-specific observed range may differ.

PSPI(a) = a4 + max(a6,a7) + max(a9,a10) + a43.

Legacy Hybrid: 48-unit GRU on normalized six AUs plus six quality values; three exponential temporal pooling scales (decays .2, .65, 2 per sample); quality-biased attention over hidden states; concatenated current AU/quality, history, context and reconstructed prior; residual prediction clamp(PSPI(reconstructed AU) + 4 * MLP(features), 0,16). Ensemble = (1-beta)*GRU + beta*Hybrid, beta selected on validation. This is a GRU/attention hybrid, not a full Transformer encoder. Existing quality weights and thresholds are engineering heuristics, not clinical confidence.

## Data and validation contract
CSV loader in legacy `v01.py` provides a starting point; `train_hybrid.py` does not yet accept a real CSV. Proposed row fields: subject, clip, frame, timestamp_s, split, au4, au6, au7, au9, au10, au43, q_au4, q_au6, q_au7, q_au9, q_au10, q_au43, target. Validate ranges, duplicates, continuity, missing data, consent/provenance. Reference target must be independently annotated PSPI when evaluating video-to-expression performance. Do not feed reference AUs as predicted input to a model targeting their deterministic PSPI. A separate noisy-annotation reconstruction study is permitted only if labelled as such. Choose actual sampling cadence from dataset/extractor and document it; use identical training and live inference cadence, resampling or retraining if necessary. No cross-clip or future-frame windows. No test labels in model selection. Report coverage alongside error and separate conditional from unconditional performance. Restricted data remains local.

## Historical synthetic evidence
15 epochs each; seeds 311, 419, 521; 30/7/8 simulated subject split with 40 windows per subject. Total 960 test windows across runs. MAE: fixed PSPI 1.2281, standard GRU .7835174, wider GRU .7976703, hybrid .7469740, blend .7316480. Blend mean MAE reduction ~6.62%; hybrid alone ~4.66%. Hybrid loses on seed 419; blend wins all three. Parameters: GRU 8,977, wider GRU 16,349, hybrid 16,689, ensemble 25,666. Same generator, no independent clinical data, no statistical significance or compute-matched ensemble comparison established. `legacy_arpt/hybrid_results/metrics.json` is historical evidence. Checkpoint mode is synthetic. Never call these clinical metrics.

## Future module output interface
Example only, not a measurement:
```json
{"modality":"face","timestamp":"ISO-8601 timestamp","status":"insufficient_input","score":null,"scale":"PSPI_0_16","quality":0.0,"mode":"proxy_demo","model_version":"arpt_v0.3","provenance":"local_webcam"}
```
Quality is an input-quality heuristic, not a probability of correctness. No signal => null. Never equate expression score to subjective pain intensity, lack of expression to lack of pain, or score/16 to probability of pain.

## References / access
- Official archive information: https://www.jeffcohn.net/Resources/ (verify current authorized access procedure before obtaining data).
- OpenFace AU coverage: https://github.com/TadasBaltrusaitis/OpenFace/wiki/Action-Units (no AU43 in documented list; AU45 is blink).
- MediaPipe Face Landmarker: https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker (blendshapes are not FACS ground truth).
