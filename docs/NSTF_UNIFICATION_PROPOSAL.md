# NSTF / spinal unification — proposal (for team decision)

Two NSTF/spinal implementations now live in the repo after `dev/final-integration`
merged `origin/main` (which carries Sarvesh's frontend, PR #3). **This is a proposal,
not an applied change.** Nothing here has been deleted or rewritten; the decision —
especially which backend owns spinal — is the team's (notably Sarvesh's, since it
touches his frontend/service).

## 1. What exists today

| Concern | **A · `spinal/` package + `application/backend/`** (this branch) | **B · `application/frontend/`** (Sarvesh, PR #3) |
| --- | --- | --- |
| NSTF model | `spinal/models/nstfnet.py` — parameterized channels/hidden, **masked** attention, `NSTFNetInference` gating, `ClassicalBaseline`, param count, tests | `nstf_model.py` — fixed 37-ch, leaner; **same architecture/math** |
| Signal front end | explicit S2 ADC encode/reconstruct, S3 SSP + anti-alias decimate, S5 PSD | `virtual_model.amplify` (gain) + `simulated_calibrated`; mean/scale normalize |
| Inference API | in-process `spinal_infer({z, meta})`; validates dims/order/NaN/inf/saturation/provenance; reviewed-flag gate; all-invalid-mask abstain | HTTP `nstf_service.py` `POST /api/spinal/infer` (**packet** schema `neurotwin.spinal.replay.v1`); contract-match gate; flat-window abstain |
| Training | `spinal/training/train.py` — **participant-disjoint**, classical baseline comparator | `train_nstf.py` — window-level, **held-out + distribution-shift** test |
| Checkpoint | `runs/spinal_nstfnet_synth.pt` `{reviewed, validation, standardizer:{mu,sigma}}` | `local_data/nstf-synthetic.pt` `{model_version, schema_version, channels, mean, scale}` |
| Serving | `application.backend.run` (`/replay`, `/api/monitor/state`, `/api/alerts/*`, `/api/spinal/infer`) + alert engine + voice + explanation | `serve.py` (:5173) static NeuroTwin UI + `nstf_service.py` (:8001) |
| UI | my `ui.py` `/replay` (functional) | **polished** `index.html` / `neurotwin.js` / `virtual_monitor.js` (5-screen clinical UI) |

**Already unified (important):** Sarvesh's `serve.py` proxies `GET /api/state` to **my**
multimodal backend at `:8000` and validates its `modality/modalities/fusion_status`
schema. So the **live face/body/sound path is already integrated** — his UI consumes
my backend. The duplication is **only the spinal path**.

**Not duplicated (leave as-is):** `virtual_model.py` + `virtual_model.json` are a
separate dependency-free tiny CNN for the Screen-2 amplification demo — not NSTF.
Keep it.

## 2. The real conflict

Both define `POST /api/spinal/infer` with **incompatible** request/response schemas:
- **B** expects a `packet` (`schema_version`, `source:"synthetic"`, `scenario`,
  `event_id` 32-hex, `tensor:[1][37][500]`, range ±1000) and returns
  `response_score` + `event_detected`.
- **A** expects `{z:[[…]], meta:{source, channel_order, fs}}` and returns a
  data-contract spinal record (`features`, `prediction`, `quality`, `note`).

They currently run on different ports so they don't collide at runtime, but two
endpoints of the same name with different contracts is a maintenance hazard and the
core thing to reconcile.

## 3. Options

**Option A — Single shared model library; keep both shells.** Make `spinal/` the one
source of truth for `NSTFNet` + preprocessing; `nstf_service.py` imports it instead of
its local `nstf_model.py`. Reconcile the two `/api/spinal/infer` schemas into one.
*Pro:* one model + one test suite, both front ends kept. *Con:* touches his service
imports + contract.

**Option B — Contract bridge only (lowest risk).** Define one shared request/response
contract; add an adapter so either front end can call either backend; leave both
models for now. *Pro:* nothing deleted. *Con:* model duplication persists.

**Option C — My backend is the single spinal compute; keep his UI (recommended).**
His frontend calls **my** backend's `/api/spinal/infer`; I add a compatibility route
that accepts his `packet` schema (so his JS works unchanged), backed by `spinal/`.
Fold the shared `NSTFNet` + his distribution-shift test into `spinal/`; retire the
duplicate `nstf_model.py` **only with Sarvesh's sign-off**. *Pro:* his polished 5-screen
UI preserved; one compute backend that already powers his live `/api/state`, plus my
alert/voice/explanation/monitor integration. *Con:* removes his separate `nstf_service`
(his OK required).

**Option D — His service is canonical; my backend drops its spinal endpoint.** Opposite
of C. *Con:* loses my integrated replay → alert → voice → explanation flow, which is
more complete than the standalone service.

## 4. Recommendation — Option C (hybrid with A)

Rationale: his **frontend** is the better presentation layer (keep it); my **backend**
is the richer compute layer (full signal chain, validation, alert state machine, voice,
explanation, four-modality fusion) and his UI already depends on it for live state.
Converging spinal onto my backend minimizes moving parts and gives one model, one
contract, one test suite — while preserving everything the user sees.

### Migration (only after Sarvesh signs off)
1. Add a compatibility route to `application.backend.run`: accept the
   `neurotwin.spinal.replay.v1` **packet** schema at `/api/spinal/infer` (or a
   `/api/spinal/replay` alias), translate to `spinal_infer`, and return a response
   shaped like B's (`response_score`, `event_detected`, `status`) so `neurotwin.js`
   needs no change.
2. Point `serve.py --spinal-port` at my backend's port (or have the frontend call it
   directly); his `spinal_replay.submit_replay` stays as the client.
3. Make `spinal/models/nstfnet.py` the shared model; port his **distribution-shift
   test** into `spinal/training/` (it's a good addition). Retire `application/frontend/
   nstf_model.py`, `nstf_service.py`, `train_nstf.py` **with his agreement**; keep
   `virtual_model*` and the whole UI.
4. One checkpoint schema: extend mine to carry `channels` + `model_version` so both
   validators are satisfied.
5. Keep contracts honest: synthetic-only, abstention preserved, provenance segregated.

### Do not touch
His `index.html`, `neurotwin.css/js`, `virtual_monitor.js`, `virtual_model*`, assets,
and the 5-screen layout. This is a backend/model convergence, not a UI change.

## 5. Decision needed
1. Which backend owns spinal compute? (recommend: mine, Option C.)
2. The single `/api/spinal/infer` contract — adopt B's packet shape for frontend
   compatibility? (recommended.)
3. OK to retire the duplicate model/service/training files in `application/frontend/`
   (keeping all UI + `virtual_model`), or keep them behind Option B's bridge?

Once chosen, I can implement it on a branch for review. No teammate code is changed
until then.
