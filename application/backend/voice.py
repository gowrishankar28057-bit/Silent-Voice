"""Voice notification: real ElevenLabs TTS integration with a safe fallback chain.

Server-side only. Sends ONLY de-identified, deterministic template lines -- never
patient data, never a cause, remedy, drug or action. Configuration comes from the
environment (never hard-coded, never sent to the browser, never committed):

  ELEVENLABS_API_KEY           (required to actually synthesize; empty => fallback)
  ELEVENLABS_VOICE_ID          (authorized stock voice id)
  ELEVENLABS_MODEL_ID          (default eleven_flash_v2_5)
  ELEVENLABS_ENABLED           (true/false)
  ELEVENLABS_MAX_SESSION_CHARS (credit guard; default 1000)

Fallback chain: ElevenLabs -> cached audio -> browser speech synthesis -> text.
Identical messages are cached by sha256(text|voice|model) and never regenerated.
A real API call happens only when ENABLED and a key AND a voice id are present, and
only within the session character budget. Audio is cached under runs/ (gitignored).

No credits are purchased and no overage/billing/subscription change is ever made.
"""
import hashlib
import os
import time
import urllib.request

# Deterministic, de-identified templates (master prompt section 10).
TEMPLATES = {
    "generic": ("Simulation alert. Possible distress-related evidence detected. "
                "Please assess the patient and follow the approved care protocol."),
    "spinal_sim": ("Attention. NeuroTwin has detected an abnormal response in the "
                   "simulated hand-region examination. Please assess the patient and "
                   "confirm their care requirements."),
    "live_research": ("Attention. Changes associated with possible discomfort have "
                      "been observed. Please assess the patient and follow the "
                      "approved care protocol."),
}
ELEVEN_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
DEFAULT_MODEL = "eleven_flash_v2_5"


class VoiceConfig:
    def __init__(self, enabled=False, api_key="", voice_id="", model_id=DEFAULT_MODEL,
                 max_session_chars=1000):
        self.enabled = bool(enabled)
        self.api_key = api_key or ""
        self.voice_id = voice_id or ""
        self.model_id = model_id or DEFAULT_MODEL
        self.max_session_chars = int(max_session_chars)

    @classmethod
    def from_env(cls, env=None):
        env = env or os.environ
        return cls(
            enabled=str(env.get("ELEVENLABS_ENABLED", "")).lower() in ("1", "true", "yes"),
            api_key=env.get("ELEVENLABS_API_KEY", ""),
            voice_id=env.get("ELEVENLABS_VOICE_ID", ""),
            model_id=env.get("ELEVENLABS_MODEL_ID", DEFAULT_MODEL),
            max_session_chars=int(env.get("ELEVENLABS_MAX_SESSION_CHARS", "1000") or 1000))

    def can_synthesize(self):
        return bool(self.enabled and self.api_key and self.voice_id)


def _elevenlabs_transport(text, voice_id, model_id, api_key, timeout=10):  # pragma: no cover
    body = ('{"text": %s, "model_id": %s}' % (_json_str(text), _json_str(model_id))).encode()
    req = urllib.request.Request(
        ELEVEN_URL.format(voice_id=voice_id), data=body,
        headers={"xi-api-key": api_key, "Content-Type": "application/json",
                 "Accept": "audio/mpeg"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


class VoiceNotifier:
    """`transport(text, voice_id, model_id, api_key, timeout) -> audio bytes` is
    injectable for tests (and defaults to the real ElevenLabs REST call)."""

    def __init__(self, config=None, transport=None, cache_dir=None, timeout=10,
                 enable_external=None):
        self.config = config or VoiceConfig.from_env()
        if enable_external is not None:            # back-compat convenience
            self.config.enabled = bool(enable_external)
        self.transport = transport or _elevenlabs_transport
        self.cache_dir = cache_dir or os.path.join("runs", "voice_cache")
        self.timeout = timeout
        self.session_chars = 0
        self._mem_cache = {}                        # hash -> audio bytes (this process)

    @staticmethod
    def _key(text, voice_id, model_id):
        return hashlib.sha256(f"{text}|{voice_id}|{model_id}".encode()).hexdigest()

    def _cache_path(self, key):
        return os.path.join(self.cache_dir, key + ".mp3")

    def _cached_bytes(self, key):
        if key in self._mem_cache:
            return self._mem_cache[key]
        p = self._cache_path(key)
        if os.path.exists(p):
            with open(p, "rb") as f:
                b = f.read()
            self._mem_cache[key] = b
            return b
        return None

    def _store(self, key, audio):
        self._mem_cache[key] = audio
        try:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(self._cache_path(key), "wb") as f:
                f.write(audio)
        except Exception:
            pass                                    # cache is best-effort

    def notify(self, template="generic"):
        """Synthesize (or fall back for) a de-identified template line. Always
        returns a dict with mode, text, spoken_remotely, latency_ms."""
        text = TEMPLATES.get(template, TEMPLATES["generic"])
        key = self._key(text, self.config.voice_id, self.config.model_id)
        t0 = time.monotonic()

        cached = self._cached_bytes(key)
        if cached is not None:
            return {"mode": "cached", "spoken_remotely": True, "text": text,
                    "audio_bytes": len(cached), "cache_key": key[:12],
                    "latency_ms": round(1000 * (time.monotonic() - t0), 1)}

        if not self.config.can_synthesize():
            return {"mode": "local-fallback", "spoken_remotely": False, "text": text,
                    "reason": "ElevenLabs disabled or no API key/voice id; "
                              "use browser speech or on-screen text",
                    "latency_ms": round(1000 * (time.monotonic() - t0), 1)}

        if self.session_chars + len(text) > self.config.max_session_chars:
            return {"mode": "local-fallback", "spoken_remotely": False, "text": text,
                    "reason": "session character budget reached (credit guard)",
                    "latency_ms": round(1000 * (time.monotonic() - t0), 1)}

        try:
            audio = self.transport(text, self.config.voice_id, self.config.model_id,
                                   self.config.api_key, self.timeout)
            self.session_chars += len(text)
            self._store(key, audio)
            return {"mode": "elevenlabs", "spoken_remotely": True, "text": text,
                    "audio_bytes": len(audio), "cache_key": key[:12],
                    "latency_ms": round(1000 * (time.monotonic() - t0), 1)}
        except Exception as e:
            return {"mode": "local-fallback", "spoken_remotely": False, "text": text,
                    "reason": f"ElevenLabs call failed: {type(e).__name__}; browser fallback",
                    "latency_ms": round(1000 * (time.monotonic() - t0), 1)}


def _json_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


if __name__ == "__main__":
    # default (no key) -> local fallback, generic de-identified line
    vn = VoiceNotifier(config=VoiceConfig(enabled=True, api_key="", voice_id=""))
    out = vn.notify()
    assert out["mode"] == "local-fallback" and not out["spoken_remotely"]
    assert out["text"] == TEMPLATES["generic"]

    # mock transport -> elevenlabs then cached (no regeneration)
    calls = {"n": 0}
    def mock(text, v, m, k, timeout):
        calls["n"] += 1
        return b"FAKEAUDIO" * 10
    cfg = VoiceConfig(enabled=True, api_key="sk-test", voice_id="Rachel", max_session_chars=1000)
    import tempfile
    vn2 = VoiceNotifier(config=cfg, transport=mock, cache_dir=tempfile.mkdtemp())
    r1 = vn2.notify("spinal_sim")
    assert r1["mode"] == "elevenlabs" and r1["audio_bytes"] > 0 and calls["n"] == 1
    r2 = vn2.notify("spinal_sim")
    assert r2["mode"] == "cached" and calls["n"] == 1          # cached, not regenerated

    # session budget guard blocks a long new message
    cfg2 = VoiceConfig(enabled=True, api_key="sk", voice_id="v", max_session_chars=5)
    vn3 = VoiceNotifier(config=cfg2, transport=mock, cache_dir=tempfile.mkdtemp())
    assert vn3.notify("live_research")["mode"] == "local-fallback"
    print("PASS voice  elevenlabs(mock)+cache+budget+fallback; templates=%d" % len(TEMPLATES))
