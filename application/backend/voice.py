"""Voice notification: optional server-side ElevenLabs TTS with local fallback.

Sends ONLY a fixed, de-identified, generic line -- never patient data, never a
cause, remedy, drug or action on a patient:

  'Simulation alert. Possible distress-related evidence detected. Please assess
   the patient and follow the approved care protocol.'

External TTS is OFF by default and requires BOTH an explicit opt-in and an API
key supplied via the environment (ELEVENLABS_API_KEY) -- never hard-coded, never
sent to the browser, never committed. Without opt-in/key the notifier returns the
text for a LOCAL fallback (browser speech synthesis or on-screen text). Using an
external service requires the operator's consent because it transmits the generic
line off-device.
"""
import os
import urllib.request

GENERIC_TEXT = ("Simulation alert. Possible distress-related evidence detected. "
                "Please assess the patient and follow the approved care protocol.")
ELEVEN_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"


class VoiceNotifier:
    def __init__(self, enable_external=False, voice_id="Rachel",
                 api_key_env="ELEVENLABS_API_KEY"):
        self.enable_external = bool(enable_external)
        self.voice_id = voice_id
        self.api_key_env = api_key_env

    def _external_available(self):
        return self.enable_external and bool(os.environ.get(self.api_key_env))

    def notify(self, text=GENERIC_TEXT, timeout=10):
        """Return a result dict. Only attempts the network call when explicitly
        enabled AND a key is present; otherwise local fallback."""
        text = GENERIC_TEXT                      # enforce generic, de-identified line
        if not self._external_available():
            return {"mode": "local-fallback", "spoken_remotely": False,
                    "text": text,
                    "reason": "external TTS disabled or no API key; use local speech/text"}
        try:                                     # pragma: no cover (no network in tests)
            key = os.environ[self.api_key_env]
            body = ('{"text": %s, "model_id": "eleven_monolingual_v1"}'
                    % _json_str(text)).encode()
            req = urllib.request.Request(
                ELEVEN_URL.format(voice_id=self.voice_id), data=body,
                headers={"xi-api-key": key, "Content-Type": "application/json",
                         "Accept": "audio/mpeg"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                audio = r.read()
            return {"mode": "elevenlabs", "spoken_remotely": True,
                    "text": text, "audio_bytes": len(audio)}
        except Exception as e:                   # pragma: no cover
            return {"mode": "local-fallback", "spoken_remotely": False,
                    "text": text, "reason": f"external TTS failed: {type(e).__name__}"}


def _json_str(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


if __name__ == "__main__":
    vn = VoiceNotifier(enable_external=False)
    out = vn.notify()
    assert out["mode"] == "local-fallback" and out["spoken_remotely"] is False
    assert out["text"] == GENERIC_TEXT
    # even enabled, without a key it falls back (no network attempted)
    vn2 = VoiceNotifier(enable_external=True, api_key_env="SILENTVOICE_NO_SUCH_KEY")
    assert vn2.notify()["mode"] == "local-fallback"
    # generic text is enforced even if a caller passes identifying text
    assert vn.notify("patient John Doe room 4 is in pain")["text"] == GENERIC_TEXT
    print("PASS voice  generic de-identified line; external off by default")
