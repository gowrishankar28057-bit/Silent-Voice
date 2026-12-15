# SilentVoice — four-modality build handoff (Face · Body · Sound · Spinal)

Research prototype. Not a medical device. No clinical claims, no pain induction,
no fabricated metrics. This document records the current, verified state of the
`dev/spinal-nstf` branch (built on `dev/three-modality`).

## 1. Per-module status (trained / untrained / validated)

| Module | What runs (measured/engineering) | Learned output | Status |
| --- | --- | --- | --- |
| **Face** (Hybrid ARPT) | Landmarks, PSPI 0–16 contract, eye-state, quality/occlusion gates | Reviewed local checkpoints | Measured + **local-trained** (observer-rating task); not clinical |
| **Body** (HARM-Net v2) | ROI, optical flow, signed expansion, respiration (0.25 Hz check), proximity | Gated `unavailable` without reviewed checkpoint | Measured only (no abdominal-motion labels) |
| **Sound** (RAST-Net) | Log-mel (64), descriptors, quality attention | Gated `unavailable`; synthetic demo checkpoint optional | Measured only (events ≠ pain) |
| **Spinal** (NSTF-Net) | S2 ADC, S3 SSP/decimate, S4 standardize, S5 PSD | Gated `unavailable`; **synthetic** demo checkpoint | Measured + synthetic demo; **not** clinical |
| **Fusion** (reliability-aware) | Masked softmax, availability/quality weighting, provenance segregation | 4-way learned fusion `unavailable` (no shared labels) | Independent synchronized evidence only |

Learned outputs are **never** random: without a reviewed checkpoint the inference
wrappers return `unavailable` with a reason. Synthetic-trained scores are labelled
`SYNTHETIC-TRAINED, not clinically validated` wherever they appear.

## 2. NSTF-Net math mapping (NSTF_FORMULAS.md → code)

| Spec | Implementation |
| --- | --- |
| S1 acquisition `x = s + c + m + n` | `spinal/signal_processing/simulate.py` (labelled synthetic; software only) |
| S2 amplifier + ADC (Δ=2V_FS/2^N, saturation flag, V→µV once) | `preprocess.adc_encode` / `adc_reconstruct` |
| S3 SSP `P = I − U_k U_kᵀ`; anti-alias + decimate 10k→1k | `preprocess.ssp_projector` / `apply_ssp` / `antialias_decimate` |
| S4 standardize (train-fit µ/σ, stored in checkpoint) | `preprocess.fit_standardizer` / `standardize` |
| S5 one-sided PSD (c_k weighting, 2 Hz bins @500/1 kHz) | `spinal/mathematics/spectral.py` |
| S6 spatial 1×1 conv 37→16 | `models/nstfnet.NSTFNet.spatial` |
| S7 multi-scale temporal conv k∈{5,15,31}, concat→48, pool/4 | `NSTFNet.temporal` + `pool` |
| S8 GRU(32) | `NSTFNet.gru` |
| S9 masked attention `e_t = vᵀ tanh(W_a h_t + b_a)` | `NSTFNet` attention + `_masked_softmax` |
| S10 head 32→16→1, dropout 0.3, BCEWithLogits | `NSTFNet.head`; `NSTFNetInference` |
| F1 reliability weighting + eligibility | `multimodal/fusion/fusion.py` (`ReliabilityFusion`, `eligible_modalities`) |
| F2 persistence + dedupe + cooldown + ack | `application/backend/alerts.py` (`AlertEngine`) |
| F3 PSPI preserved as distinct target | `face/mathematics/pspi_contract.py` |

NSTF-Net parameter count: **23,217** (small-data appropriate). A classical
logistic baseline on band-power features is the required comparator.

## 3. Tests (all headless; CPU/GPU both exercised)

| Suite | Count | Command (PYTHONPATH = repo root) |
| --- | --- | --- |
| Face | 43 | run from the private face runtime (checkpoints) |
| Body | 20 | `python -P -B -m unittest discover -s body/validation` |
| Sound | 12 | `python -P -B -m unittest discover -s sound/validation` |
| Multimodal | 19 | `python -P -B -m unittest discover -s multimodal/validation` |
| Spinal | 30 | `python -P -B -m unittest discover -s spinal/validation` |
| Application (E2E) | 7 | `python -P -B -m unittest discover -s application/validation` |
| **Total** | **131** | all passing |

Spinal/app coverage includes: ADC quantization bound + saturation flag, gain
invariance, SSP orthogonality/idempotence, anti-alias rejection, 2 Hz bin spacing,
attention-sum / mask, train-only standardizer (no leakage), untrained abstention,
checkpoint-mismatch, tensor validation (NaN/inf/dims/order/saturation/provenance),
provenance segregation, alert persistence/dedupe/cooldown/acknowledge, replay
tensor propagation, corrupted-input rejection, and TTS local fallback.

## 4. Running the local app (two separated modes)

```
# PYTHONPATH must point at the repo root; Python needs numpy + torch
python -P -B -m application.backend.run --host 127.0.0.1 --port 8000
#   /live    A. live camera+mic check (face/body/sound; device test pending on CI hosts)
#   /replay  B. NeuroTwin spinal replay (virtual hammer → ADC → NSTF-Net → demo monitor)

python -P -B -m application.backend.run --self-test   # headless end-to-end check
./application/backend/run.ps1                          # PowerShell launcher (resolves a venv)
```

HTTP API: `GET /api/replay/step`, `GET /api/monitor/state`, `GET /api/alerts/latest`,
`POST /api/alerts/acknowledge`, `POST /api/spinal/infer`, `GET /api/live/{start,stop,state}`.

- **Normal = no active alert, not pain-free.** Missing evidence = `unavailable`.
- Loopback only; camera/microphone are never exposed to the network.
- ElevenLabs TTS is **off by default** (local fallback). It transmits only a fixed,
  de-identified line and needs `ELEVENLABS_API_KEY` in the environment plus
  `--enable-tts` (operator consent); the key is never committed or sent to the browser.
- The replay demo alert is an **explicit scenario rule** (`evoked` ⇒ qualifying),
  separate from any trained score; it is a *simulation* alert.

## 5. Device testing — PENDING (honest)

This build was developed and tested on a host without an attached camera/microphone.
Live mode (A) is wired to the one-camera/one-mic integrated provider, but the
**physical device test is pending** and must be run on real hardware with a
consenting volunteer. No pain induction. Live camera operation does not establish
pain-detection accuracy.

Manual live check:
```
python -P -B -m multimodal.server          # integrated camera+mic preview
# or open /live in the app and press Start with a camera index
```

## 6. Spinal datasets — gates and blockers (NOT bundled)

The spinal learned model is trained here **only on labelled synthetic fixtures**
for demonstration. Real training is **blocked pending authorization** and must
follow the spec's data discipline:

- `ds005307` (7 reported, laser-evoked), `ds004388` (40), `ds004389` (26) are
  candidate OpenNeuro datasets. The 73 participant entries are **not** 73 unique
  pain patients; electrical/laser stimulation is **not** pain and must not be
  relabelled. A pre-stimulus window is a temporal control, not a pain-free label.
- Before any download: verify actual files, participant identities, channel
  layouts (named ESG channels only; ECG/EMG auxiliary), units, event semantics,
  licensing, and participant overlap. **Ask before large downloads.**
- Evaluation must be participant-disjoint (outer leave-one-subject-out where
  feasible), with inner group validation and no augmentation leakage. If groups/
  labels are insufficient, learned inference stays `unavailable`.

No real patient data was added and **no data permissions were bypassed**. The
NeuroTwin path (Vishal's local project) was not assumed present; the adapter runs
on synthetic/authorized-recorded windows and validates every incoming tensor.

## 7. Local artifacts (gitignored — never pushed)

Weights (`*.pt`/`*.pth`/`*.onnx`), `runs/`, datasets, recordings, `.env` and
credentials stay local per `.gitignore`. Only source and tests are committed.
The synthetic spinal checkpoint `runs/spinal_nstfnet_synth.pt` is produced by
`python -P -B -m spinal.training.train` and is not part of the repo.

## 8. Limitations

Research prototype only. No clinical diagnosis, pain intensity, or C7 localization
is established. The virtual hammer and anatomical twin are schematic, not a patient
experiment. Simulated spinal evidence is never fused into a live patient
assessment. Synthetic metrics are not clinical accuracy.
