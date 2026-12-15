# SilentVoice — three-modality build handoff

Branch `dev/three-modality` (from `main` 719bd5ab). AI-assisted development
(Claude Code); authored and reviewed by the owner (gowrishankar28057-bit).
Research prototype only — **no clinical claim, no pain diagnosis or severity**.

## Status by modality (trained / pretrained / untrained)

| Module | What runs | Learned model status |
|---|---|---|
| **Face (Hybrid ARPT)** | Live Studio: mesh proxies, blink vs sustained eye-closure, expression index, quality, FPS/latency | ARPT trained on **synthetic** data only (historical); live index is an expression proxy, **not PSPI** |
| **Body (HARM-Net v2.0)** | Abdominal ROI, signed optical-flow expansion, displacement/velocity/accel, breathing rate + residual + irregularity, hand-near-abdomen | HARM-Net **untrained** → output **unavailable** (no valid abdominal-motion/pain labels) |
| **Sound (RAST-Net)** | Mic Log-Mel spectrogram, RMS/centroid/F0/HNR/voiced/recurrence | RAST-Net **untrained**, no pretrained encoder (tensorflow_hub absent) → **unavailable** |
| **Multimodal fusion** | One-clock sync, Face/Body/Sound panels on a loopback dashboard | Reliability-aware fusion **untrained** → combined score **unavailable** (no synchronized paired labels) |

Untrained outputs render as **"unavailable"**, never as a random prediction.

## Math → code mapping

- F1–F5 PSPI/ARPT: `face/mathematics/pspi_contract.py` (0–16 contract, F1 prior, legacy 15→16 rescale), `face/models/legacy_arpt/*`, live gate `face/inference/studio.py`; new blink/AU43 discriminator `face/preprocessing/eyestate.py`.
- B1 `body/preprocessing/roi.py`; B2/B3 `body/preprocessing/flow.py`; B4 `body/mathematics/respiratory.py`; B5 `body/mathematics/proximity.py`; B7 `body/models/harmnet.py`; record `body/inference/record.py`; live `body/inference/live.py`.
- S1/S2/S3 `sound/preprocessing/features.py`; S4/S5/S6 `sound/models/rastnet.py`; record `sound/inference/record.py`; live `sound/inference/live.py`.
- Fusion `multimodal/fusion/fusion.py`; sync `multimodal/synchronization/clock.py`; combine `multimodal/inference/aggregator.py`; preview `multimodal/inference/server.py`.

## Datasets / splits / checkpoints

- **No training was run** — no task-matched, permitted labels exist for abdominal motion, vocal pain events, or synchronized fusion. All reported numbers are synthetic self-tests, not clinical validation.
- Frozen Face backbones (ResNet-18, YuNet, FaceLandmarker) + historical ARPT `.pt` live in the private runtime (`face_research_codex/`), not in Git.
- Body needs `pose_landmarker_full.task` (ships in `SilentVoice_ML/models` and `silentvoice_motion/models`).

## Tests & measured results (synthetic)

- **82/82 tests pass**: Face 43 (on real checkpoints), Body 18, Sound 11, Integration 10.
- Body respiratory estimator recovers **0.25 Hz / 15 bpm**; optical-flow divergence sign is correct (expansion +, contraction −).
- Sound F0 recovers **200 Hz** from a synthetic tone; Log-Mel = 64 bands.
- Fusion weights sum to 1; all-unavailable is divide-by-zero safe; loopback server serves `/state` + dashboard.

## Synthetic training (NOT clinical)

To exercise the full train → infer path, each model was trained on a **clearly
labeled synthetic** dataset with **participant-disjoint** splits. These are
simulated numbers, not validation on real people; every checkpoint and live
output is tagged **"synthetic-trained — not clinically validated,"** and weights
are gitignored (never pushed).

| Model | Synthetic result |
|---|---|
| Face ARPT (synthetic AU) | Hybrid MAE ≈ 0.65–0.80, blend ≈ 0.63–0.73 across seeds 311/419/521 (matches historical) |
| Body HARM-Net | motion-event test **F1 = 1.0** (task separable by construction) |
| Sound RAST-Net | event **top-1 = 0.94** (macro-F1 0.34 at an untuned 0.5 threshold) |
| Fusion | **all-3 acc 0.77 > best single modality 0.71**; uni/two/three-modal compared on the same held-out subjects |

Train commands: `python -P -B -m body.train` · `-m sound.train` ·
`-m multimodal.train` · `-m face.train --device cuda --batch 32`.

**Not a substitute for real data.** Real, authorized, label-matched datasets are
still required before any claim about real people; synthetic results must never
be reported as clinical validation.

## Limits / not done

- No real-person or clinical validation; no induced pain; no trained Body/Sound/Fusion scores.
- End-to-end p50/p95 latency, FPS and VRAM under concurrent capture **not measured** (needs the owner's camera + microphone).
- Face live Studio requires the private temporal artifacts; the integrated server shows Body + Sound live with Face/Fusion as separate/unavailable panels.

## Commits (remote SHAs on `dev/three-modality`)

- Face `b23f5be` · Body `780d7dc` · Sound `1ff8192` · Integration `56f196b`

## Launch commands

See `README` note below; set `PYTHONPATH` to the repo root and use the CUDA venv.
Face runs from the private runtime (`face_research_codex`) where its checkpoints live.
