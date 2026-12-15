# SilentVoice — final integration implementation (dev/final-integration)

Research prototype. Not a medical device. No clinical claims, no pain induction, no
fabricated metrics. Built on `dev/spinal-nstf` (which carries the three-modality +
spinal work); `main` is untouched and not merged.

## What this branch adds / repairs

| Area | Change |
| --- | --- |
| **Facial stream (repair)** | `face/inference/pipeline.py` `FacePipeline` — per-frame facial evidence record from the SAME shared camera that feeds the body model. Documented 8-d fusion vector (ResNet-18 embedding summary + face geometry + temporal activity). Gated `unavailable` without checkpoints. No learned pain score in the live stream. |
| **Fusion inputs (repair)** | `multimodal/features.py` `fusion_inputs()` replaces `self.fusion.predict({}, {}, {}, cov)` with real feature vectors, availability masks (available AND fresh) and measured quality from each record. `IntegratedProvider` now feeds face+body from one camera and passes real inputs. |
| **Alert decision engine** | `application/backend/alerts.py` explicit state machine `MONITORING → EVALUATING → ALERT_ACTIVE → ACKNOWLEDGED → MONITORING` + `UNAVAILABLE`; smoothing + persistence + dedupe(event_id) + cooldown + acknowledge. |
| **ElevenLabs voice** | `application/backend/voice.py` real REST integration (env-configured), de-identified deterministic templates, sha256 caching (no regeneration), session-char credit guard, fallback chain ElevenLabs → cached → local, latency measured. Off without a key. |
| **Explanation layer** | `application/backend/explain.py` deterministic local explanation; optional Gemini layer that never overrides model availability or invents measurements. |
| **POLAR labels** | `body/preprocessing/polar_labels.py` verified corrected mapping (8→lying, 2→sitting, 7→standing) + guard against the historical 2/4/6 defect; posture ≠ pain. |
| **Launcher** | `application/backend/launch.py` backend-app launcher with honest preflight (python/numpy/torch/port/checkpoints/voice), no fabricated success. Complements the frontend's own `application/frontend/run_neurotwin.py` (Sarvesh). |
| **Docs** | DATASET_MANIFEST, NEUROTWIN_INTEGRATION, ELEVENLABS_SETUP, VALIDATION_SUMMARY, this file. |

## Architecture (unchanged cores, newly connected)

One shared camera → **FacePipeline** (embedding stream) + **BodyPipeline** (abdominal
motion). One microphone → **SoundPipeline** (RAST-Net features). Recorded/synthetic
ESG → **NSTF-Net** (spinal). All emit data-contract records on a common clock
(`Synchronizer`). `fusion_inputs` → **reliability-aware fusion** (learned output
gated `unavailable` without a reviewed, shared-label checkpoint). Monitor →
**AlertEngine** (explicit states) → **VoiceNotifier** + **ExplanationEngine**.

Live (camera/mic) and replay (recorded/simulated spinal) sessions are **segregated**:
simulated spinal is never fused into a live patient assessment.

## Honesty invariants

- Normal = no active alert, **not** pain-free. Missing evidence = `unavailable`.
- Learned outputs are gated, never random; synthetic results are clearly labelled.
- Stimulation/evoked response is not pain; posture is not pain; loudness is not pain.
- Weights, datasets, recordings, `.env` stay local (`.gitignore`). No keys in git.

## Run

```powershell
python -P -B -m application.backend.launch --port 8000             # preflight + app
python -P -B -m application.backend.run --self-test                # headless E2E
./application/backend/run.ps1                                       # PowerShell
```

## Status (honest)

Working: shared-camera face+body wiring, real fusion inputs, four-modality fusion
with segregation, spinal NSTF-Net + NeuroTwin replay, alert state machine, voice
(fallback; real audio pending a key), explanation layer, launcher. Blocked/pending:
real spinal/face/audio training on licensed data (authorized download required — see
DATASET_MANIFEST), live camera/mic device validation (no devices on the build host),
real ElevenLabs audio (no API key provided). 155 tests pass (see VALIDATION_SUMMARY).
