"""Headless tests for clock sync, aggregation and the loopback preview server."""
import json
import unittest
import urllib.request
from multimodal.clock import Synchronizer
from multimodal.aggregator import combine
from multimodal.server import LoopbackPreview, static_provider


class Sync(unittest.TestCase):
    def test_staleness_and_coverage(self):
        s = Synchronizer(max_staleness=0.4)
        s.add("face", {"status": "available"}, t=10.0)
        s.add("body", {"status": "available"}, t=10.1)
        s.add("sound", {"status": "available"}, t=9.0)
        a = s.aligned(now=10.2)
        self.assertFalse(a["face"]["stale"])
        self.assertTrue(a["sound"]["stale"])
        self.assertAlmostEqual(s.coverage(now=10.2), 2 / 3)

    def test_missing_modality(self):
        s = Synchronizer()
        a = s.aligned(now=1.0)
        self.assertIsNone(a["face"]["record"])
        self.assertTrue(a["face"]["stale"])


class Aggregate(unittest.TestCase):
    def test_combine_fusion_unavailable(self):
        aligned = {
            "face": {"record": {"status": "available", "quality": 0.8, "prediction": None}, "age_s": 0.05, "stale": False},
            "body": {"record": {"status": "available", "quality": 0.7, "prediction": None}, "age_s": 0.08, "stale": False},
            "sound": {"record": {"status": "available", "quality": 0.5, "prediction": None}, "age_s": 0.9, "stale": True},
        }
        rec = combine(aligned)
        self.assertEqual(rec["status"], "available")
        self.assertFalse(rec["modalities"]["sound"]["fresh"])
        self.assertIsNone(rec["prediction"])
        self.assertEqual(rec["fusion_status"], "unavailable")

    def test_all_unavailable(self):
        rec = combine({m: {"record": None, "age_s": None, "stale": True} for m in ("face", "body", "sound")})
        self.assertEqual(rec["status"], "unavailable")


class Server(unittest.TestCase):
    def test_loopback_serves_state_and_page(self):
        p = LoopbackPreview(static_provider, port=0)
        p.start_background()
        try:
            state = json.loads(urllib.request.urlopen(p.url + "state", timeout=5).read())
            self.assertEqual(state["modality"], "multimodal")
            self.assertEqual(state["fusion_status"], "unavailable")
            page = urllib.request.urlopen(p.url, timeout=5).read()
            self.assertIn(b"SilentVoice", page)
        finally:
            p.stop()


if __name__ == "__main__":
    unittest.main()
