# ElevenLabs voice setup (optional; local fallback by default)

Server-side text-to-speech for caregiver alerts. **Off by default** — the app runs
fully without it, using a local fallback (browser speech synthesis / on-screen text).
Only a fixed, **de-identified** template line is ever synthesized. No API key is
committed, logged, or sent to the browser.

## Configure (locally, never committed)

Copy `.env.example` to `.env` (gitignored) and fill in:

```
ELEVENLABS_API_KEY=<your authorized key>      # empty => local fallback
ELEVENLABS_VOICE_ID=<authorized stock voice id>
ELEVENLABS_MODEL_ID=eleven_flash_v2_5          # concise, low-latency English
ELEVENLABS_ENABLED=true
ELEVENLABS_MAX_SESSION_CHARS=1000              # credit guard
```

A real API call happens **only** when `ELEVENLABS_ENABLED=true` **and** a key **and**
a voice id are present, **and** the session character budget is not exceeded. The
`.env` pasted for this build had an empty key, so the app currently falls back —
**real audio playback is pending your key** in a local `.env`.

## Templates (deterministic, de-identified)

| key | line |
| --- | --- |
| `generic` | "Simulation alert. Possible distress-related evidence detected. Please assess the patient and follow the approved care protocol." |
| `spinal_sim` | "Attention. NeuroTwin has detected an abnormal response in the simulated hand-region examination. Please assess the patient and confirm their care requirements." |
| `live_research` | "Attention. Changes associated with possible discomfort have been observed. Please assess the patient and follow the approved care protocol." |

No patient data, cause, remedy, drug or dosage is ever spoken.

## Reliability & credit optimization

- **Caching** — audio is cached by `sha256(text|voice|model)` under `runs/voice_cache/`
  (gitignored). Identical messages are **never** regenerated.
- **Fallback chain** — ElevenLabs → cached audio → browser speech → on-screen text.
  The full text alert is always displayed.
- **Credit guard** — `ELEVENLABS_MAX_SESSION_CHARS` caps synthesis per session; voice
  fires only on **new** alert events, never per inference frame.
- **Failure handling** — request timeout, duplicate suppression, and graceful fallback
  on expired credentials / insufficient credits / network errors.
- The app never purchases credits, enables overage, or changes a subscription.

## Testing without spending credits

`application/validation/test_voice.py` injects a **mock transport** (no network) to
verify synthesis, caching, budget and fallback. For a real check, limit to **two**
short generations within available credits. Measured latency is returned in each
`notify()` result (`latency_ms`).

## Enable in the app

```powershell
$env:ELEVENLABS_API_KEY="..."; $env:ELEVENLABS_VOICE_ID="..."; $env:ELEVENLABS_ENABLED="true"
python -P -B -m application.backend.run --enable-tts --port 8000
```

The playback source (elevenlabs / cached / local-fallback) is shown in the monitor
panel so it is always clear where the audio came from.
