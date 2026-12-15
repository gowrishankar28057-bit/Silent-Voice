"""Contract test: Sarvesh's frontend replay client against MY backend endpoint.

Builds his packet with his own `make_packet`, POSTs it to my `/api/spinal/infer`,
and feeds the reply to his own `read_model_result` validator. If his client accepts
my server's reply, his frontend works against my backend with no change to his code.
No teammate file is modified; this only imports his modules."""
import json
import unittest
import urllib.error
import urllib.request

from application.backend.run import AppState, App
from application.frontend.spinal_replay import make_packet, read_model_result


class ReplayContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = AppState(enable_tts=False, use_checkpoint=True)
        cls.app = App(cls.state, port=0)
        cls.app.start_background()
        cls.base = cls.app.url

    @classmethod
    def tearDownClass(cls):
        cls.app.stop()

    def _post(self, packet):
        req = urllib.request.Request(
            self.base + "api/spinal/infer",
            data=json.dumps(packet, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            return json.loads(r.read())

    def test_his_client_accepts_my_reply(self):
        for scenario in ("baseline", "stimulus"):
            packet = make_packet(scenario)
            reply = self._post(packet)
            # his own validator must accept my server's reply
            result = read_model_result(reply, packet)
            self.assertIn(result["status"], ("available", "unavailable", "abstained"))
            if result["status"] == "available":
                self.assertTrue(0.0 <= result["score"] <= 1.0)
                if "event_detected" in result:
                    self.assertEqual(result["event_detected"],
                                     result["score"] >= result["decision_threshold"])

    def test_reply_echoes_event_and_schema(self):
        packet = make_packet("stimulus")
        reply = self._post(packet)
        self.assertEqual(reply["event_id"], packet["event_id"])
        self.assertEqual(reply["schema_version"], packet["schema_version"])
        self.assertEqual(reply["source"], packet["source"])

    def test_malformed_packet_rejected(self):
        packet = make_packet("baseline")
        packet["units"] = "mV"                      # violates the contract
        req = urllib.request.Request(
            self.base + "api/spinal/infer",
            data=json.dumps(packet).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

    def test_my_zmeta_path_still_works(self):
        # the native {z, meta} contract is unchanged (not a replay packet)
        from spinal.signal_processing.simulate import simulate_window
        ev, _ = simulate_window("evoked", seed=3)
        meta = {"source": "simulated", "channel_order": self.state.schema.names, "fs": 1000}
        req = urllib.request.Request(
            self.base + "api/spinal/infer",
            data=json.dumps({"z": ev.tolist(), "meta": meta}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=5) as r:
            rec = json.loads(r.read())
        self.assertEqual(rec["modality"], "spinal")


if __name__ == "__main__":
    unittest.main()
