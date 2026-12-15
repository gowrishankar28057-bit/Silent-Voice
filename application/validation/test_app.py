"""Headless end-to-end tests for the SilentVoice app (endpoints, alerts, replay).

Device-free: exercises the HTTP API over loopback. Does not require a camera,
microphone, or a trained checkpoint (robust to its absence)."""
import json
import unittest
import urllib.request

from application.backend.run import AppState, App
from spinal.signal_processing.simulate import simulate_window


class AppE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = AppState(enable_tts=False, use_checkpoint=True)
        cls.app = App(cls.state, port=0)
        cls.app.start_background()
        cls.base = cls.app.url

    @classmethod
    def tearDownClass(cls):
        cls.app.stop()

    def get(self, path):
        return json.loads(urllib.request.urlopen(self.base + path, timeout=5).read())

    def post(self, path, obj):
        req = urllib.request.Request(self.base + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=5).read())

    def test_index_served(self):
        html = urllib.request.urlopen(self.base, timeout=5).read()
        self.assertIn(b"NEUROTWIN", html)
        self.assertIn(b"not pain-free", html)

    def test_replay_control_normal(self):
        s = self.get("api/replay/step?condition=control")
        self.assertEqual(s["monitor"]["status"], "normal")
        self.assertEqual(s["record"]["source"], "simulated")

    def test_replay_tensor_propagation(self):
        ev = self.get("api/replay/step?condition=evoked")
        ct = self.get("api/replay/step?condition=control")
        self.assertNotEqual(ev["record"]["features"]["band_power_mean"],
                            ct["record"]["features"]["band_power_mean"])

    def test_evoked_raises_simulation_alert_then_ack(self):
        for _ in range(3):
            s = self.get("api/replay/step?condition=evoked")
        self.assertEqual(s["monitor"]["status"], "alert")
        alert = s["monitor"]["active_alert"]
        self.assertEqual(alert["kind"], "simulation-alert")
        self.assertEqual(s["monitor"]["voice"]["mode"], "local-fallback")
        self.assertIn("assess the patient", s["monitor"]["voice"]["text"])
        self.assertTrue(self.post("api/alerts/acknowledge", {"alert_id": alert["alert_id"]})["ok"])
        self.assertEqual(self.get("api/monitor/state")["status"], "normal")

    def test_corrupted_input_rejected(self):
        s = self.get("api/replay/step?condition=evoked&corrupt=1")
        self.assertEqual(s["record"]["status"], "error")

    def test_spinal_infer_api_validation(self):
        ev, _ = simulate_window("evoked", seed=9)
        meta = {"source": "simulated", "channel_order": self.state.schema.names, "fs": 1000}
        ok = self.post("api/spinal/infer", {"z": ev.tolist(), "meta": meta})
        self.assertEqual(ok["modality"], "spinal")
        self.assertIn(ok["status"], ("unavailable", "available"))
        bad = self.post("api/spinal/infer", {"z": ev[:5].tolist(), "meta": meta})
        self.assertEqual(bad["status"], "error")
        missing = self.post("api/spinal/infer", {"z": ev.tolist(), "meta": {}})
        self.assertEqual(missing["status"], "error")

    def test_live_state_unavailable_headless(self):
        ls = self.get("api/live/state")
        self.assertEqual(ls["status"], "unavailable")
        self.assertIn("pending", ls["note"])


if __name__ == "__main__":
    unittest.main()
