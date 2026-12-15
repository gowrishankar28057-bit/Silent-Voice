# SilentVoice — validation summary (dev/final-integration)

All results below are actual runs on the build host (Windows 11, Python 3.13.3,
torch 2.10.0+cu126, CUDA available). No results are fabricated. Device-dependent
items are marked **pending**.

## Test suite — 155 passing

| Suite | Tests | Command (PYTHONPATH = repo root) |
| --- | --- | --- |
| Face (+ shared-camera pipeline) | 48 | run from the private face runtime (checkpoints) |
| Body (+ POLAR label contract) | 24 | `python -P -B -m unittest discover -s body/validation` |
| Sound | 12 | `python -P -B -m unittest discover -s sound/validation` |
| Multimodal (+ fusion inputs, 4-way) | 25 | `python -P -B -m unittest discover -s multimodal/validation` |
| Spinal (NSTF-Net) | 30 | `python -P -B -m unittest discover -s spinal/validation` |
| Application (E2E + voice) | 16 | `python -P -B -m unittest discover -s application/validation` |
| **Total** | **155** | all OK |

### Coverage of the mandated checks
Shared-camera facial stream · microphone processing · missing/stale modalities ·
correct feature-vector dimensions · model checkpoint loading · spinal tensor
validation (dims/order/NaN/inf) · amplifier gain reconstruction · ADC quantization &
clipping · NSTF-Net inference & attention/mask · four-modality fusion · synthetic/
live provenance separation · alert eligibility & state machine · duplicate-alert
suppression · cooldown & acknowledge · ElevenLabs integration (mock) & caching &
budget · voice fallback · explanation layer (local + Gemini mock) · POLAR label
correction & posture≠pain guard · payload-bounded spinal API · full app startup
(`--self-test`) · launcher preflight.

## Browser validation (loopback, actual screenshots taken)

Driven in the in-app browser against `http://127.0.0.1:8077`:
- **/replay** renders the monochrome NeuroTwin UI (SIGNAL→ADC→TENSOR, NSTF-NET, MONITOR).
- Virtual-hammer `evoked` strike: waveform (raw + reconstructed), ADC stages
  (saturated_fraction 0, recon error ≈ 3×10⁻⁵ µV), NSTF-Net **available** score 0.9996
  labelled *SYNTHETIC-TRAINED, not clinically validated*.
- Three `evoked` strikes → **ALERT** (`alert_state: ALERT_ACTIVE`) with the `spinal_sim`
  voice line (local-fallback), the local **EXPLANATION** (suggested assessment +
  uncertainty), and an **Acknowledge** control → returns to **NORMAL**.
- `control` window → stays NORMAL. Corrupted input → record `error`, no alert.
- **/live** renders face/body/sound as `unavailable (stale)` with the device-pending
  note and fusion `unavailable` (no devices on this host).

## Latency (measured, CPU, batch 1)

| Stage | p50 | p95 |
| --- | --- | --- |
| NSTF-Net forward | 5.9 ms | 6.8 ms |
| Replay step (simulate + ADC + NSTF + record) | 10.8 ms | 12.1 ms |
| Voice notify (local fallback) | < 1 ms | — |

NSTF-Net parameter count: 23,217.

## Synthetic training results (clearly labelled; not clinical)

| Model | Held-out result | Notes |
| --- | --- | --- |
| Spinal NSTF-Net | AUROC 1.0 vs band-power baseline ~0.48 | subject-disjoint synthetic |
| Sound RAST-Net | top-1 ~0.94 / macro-F1 ~0.34 | speaker-disjoint synthetic |
| Body posture (local POLAR, corrected) | balanced acc 0.935 | posture, **not pain** |

## Pending / blockers (honest)

- **Live camera/microphone device validation — pending.** No devices on the build
  host. Live wiring + headless tests done; run `python -P -B -m multimodal.server`
  with a consenting volunteer to validate on real hardware. No pain induction.
- **Real ElevenLabs audio — pending** a key in local `.env` (the provided config had
  an empty `ELEVENLABS_API_KEY`). Integration + caching + fallback verified via mock.
- **Real spinal/face/audio training — blocked** pending authorized dataset download
  (OpenNeuro ds005307/4388/4389, UNBC/Delaware, AudioSet/FSD50K). See DATASET_MANIFEST.
  No restricted data fetched; no access controls bypassed.
- Face stream on a host without `checkpoints/` reports `unavailable` (honest).
