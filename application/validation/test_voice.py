"""Tests for ElevenLabs integration (mock transport), caching, budget, fallback,
and the local/Gemini explanation layer. No network, no real key."""
import tempfile
import unittest

from application.backend.voice import VoiceNotifier, VoiceConfig, TEMPLATES
from application.backend.explain import ExplanationEngine


class Voice(unittest.TestCase):
    def test_no_key_local_fallback(self):
        vn = VoiceNotifier(config=VoiceConfig(enabled=True, api_key="", voice_id=""))
        out = vn.notify()
        self.assertEqual(out["mode"], "local-fallback")
        self.assertFalse(out["spoken_remotely"])
        self.assertEqual(out["text"], TEMPLATES["generic"])

    def test_enabled_but_no_key_still_fallback(self):
        # mirrors the pasted .env (ENABLED=true, API_KEY empty) -> no call
        cfg = VoiceConfig.from_env({"ELEVENLABS_ENABLED": "true", "ELEVENLABS_API_KEY": "",
                                    "ELEVENLABS_VOICE_ID": ""})
        self.assertFalse(cfg.can_synthesize())
        self.assertEqual(VoiceNotifier(config=cfg).notify()["mode"], "local-fallback")

    def test_mock_synthesis_then_cache(self):
        calls = {"n": 0}
        def mock(text, v, m, k, timeout):
            calls["n"] += 1
            return b"AUDIO" * 20
        cfg = VoiceConfig(enabled=True, api_key="sk-test", voice_id="v", max_session_chars=1000)
        vn = VoiceNotifier(config=cfg, transport=mock, cache_dir=tempfile.mkdtemp())
        r1 = vn.notify("spinal_sim")
        self.assertEqual(r1["mode"], "elevenlabs")
        self.assertGreater(r1["audio_bytes"], 0)
        self.assertIn("latency_ms", r1)
        r2 = vn.notify("spinal_sim")
        self.assertEqual(r2["mode"], "cached")        # not regenerated
        self.assertEqual(calls["n"], 1)

    def test_session_budget_guard(self):
        cfg = VoiceConfig(enabled=True, api_key="sk", voice_id="v", max_session_chars=5)
        vn = VoiceNotifier(config=cfg, transport=lambda *a: b"X", cache_dir=tempfile.mkdtemp())
        self.assertEqual(vn.notify("live_research")["mode"], "local-fallback")

    def test_templates_are_deidentified(self):
        for key, text in TEMPLATES.items():
            self.assertNotIn("name", text.lower())
            self.assertTrue(text.strip().endswith("."))

    def test_transport_failure_falls_back(self):
        def boom(*a):
            raise RuntimeError("network")
        cfg = VoiceConfig(enabled=True, api_key="sk", voice_id="v")
        vn = VoiceNotifier(config=cfg, transport=boom, cache_dir=tempfile.mkdtemp())
        self.assertEqual(vn.notify()["mode"], "local-fallback")


class Explain(unittest.TestCase):
    def test_local_explanation_structure(self):
        e = ExplanationEngine(enabled=False).explain(
            "alert", alert_active=True, source="simulated",
            model_state="loaded (synthetic-trained; not clinical)",
            available_modalities=["spinal"])
        self.assertEqual(e["engine"], "local")
        for k in ("observed_indicators", "evidence_source", "uncertainty",
                  "suggested_assessment", "disclaimer"):
            self.assertIn(k, e)

    def test_gemini_layer_preserves_model_state(self):
        e = ExplanationEngine(enabled=True, api_key="g",
                              gemini_transport=lambda f: "summary").explain(
            "alert", alert_active=True, source="simulated", model_state="unavailable")
        self.assertEqual(e["engine"], "gemini")
        self.assertEqual(e["model_state"], "unavailable")   # never overridden

    def test_gemini_failure_local_fallback(self):
        def boom(f):
            raise RuntimeError()
        e = ExplanationEngine(enabled=True, api_key="g", gemini_transport=boom).explain("normal")
        self.assertEqual(e["engine"], "local")


if __name__ == "__main__":
    unittest.main()
