"""Four-way fusion + provenance-segregation tests (face/body/sound/spinal)."""
import unittest
import torch

from multimodal.fusion import (ReliabilityFusion, FusionInference, eligible_modalities,
                               MODALITIES_4, DEFAULT_DIMS_4, FUSION_VERSION)


class FourWay(unittest.TestCase):
    def setUp(self):
        self.feats = {m: torch.randn(1, d) for m, d in DEFAULT_DIMS_4.items()}
        self.ones = {m: torch.ones(1) for m in MODALITIES_4}

    def test_weights_sum_to_one(self):
        with torch.no_grad():
            _, alpha = ReliabilityFusion(DEFAULT_DIMS_4)(self.feats, self.ones, self.ones)
        self.assertAlmostEqual(sum(float(a) for a in alpha.values()), 1.0, places=5)

    def test_unavailable_spinal_zero_weight(self):
        avail = dict(self.ones); avail["spinal"] = torch.zeros(1)
        with torch.no_grad():
            _, alpha = ReliabilityFusion(DEFAULT_DIMS_4)(self.feats, avail, self.ones)
        self.assertAlmostEqual(float(alpha["spinal"]), 0.0, places=5)

    def test_untrained_fourway_unavailable(self):
        out = FusionInference().predict(self.feats, self.ones, self.ones, 1.0)
        self.assertEqual(out["status"], "unavailable")

    def test_reviewed_fourway_loads(self):
        net = ReliabilityFusion(DEFAULT_DIMS_4)
        ck = {"state_dict": net.state_dict(), "dims": DEFAULT_DIMS_4, "shared": 32,
              "n_out": 1, "reviewed": True, "version": FUSION_VERSION}
        inf = FusionInference(ck)
        self.assertEqual(set(inf.modalities), set(MODALITIES_4))
        self.assertEqual(inf.predict(self.feats, self.ones, self.ones, 1.0)["status"], "available")


class Segregation(unittest.TestCase):
    def test_simulated_spinal_excluded_from_live(self):
        recs = {"face": {"status": "available", "source": "live", "fresh": True},
                "body": {"status": "available", "source": "live", "fresh": True},
                "spinal": {"status": "available", "source": "simulated", "fresh": True}}
        elig, dropped = eligible_modalities(recs, live_session=True)
        self.assertEqual(set(elig), {"face", "body"})
        self.assertIn("spinal", dropped)

    def test_live_stream_excluded_from_replay(self):
        recs = {"spinal": {"status": "available", "source": "simulated", "fresh": True},
                "face": {"status": "available", "source": "live", "fresh": True}}
        elig, dropped = eligible_modalities(recs, live_session=False)
        self.assertEqual(elig, ["spinal"])
        self.assertIn("face", dropped)

    def test_stale_and_unavailable_dropped(self):
        recs = {"face": {"status": "available", "source": "live", "fresh": False},
                "body": {"status": "unavailable", "source": "live", "fresh": True}}
        elig, dropped = eligible_modalities(recs, live_session=True)
        self.assertEqual(elig, [])
        self.assertEqual(set(dropped), {"face", "body"})


if __name__ == "__main__":
    unittest.main()
