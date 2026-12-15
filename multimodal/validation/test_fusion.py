"""Headless tests for reliability-aware fusion and its 'unavailable' gating."""
import unittest
import torch
from multimodal.fusion import ReliabilityFusion, FusionInference, MODALITIES


class Fusion(unittest.TestCase):
    def setUp(self):
        self.feats = {"face": torch.randn(1, 8), "body": torch.randn(1, 11), "sound": torch.randn(1, 6)}
        self.ones = {m: torch.ones(1) for m in MODALITIES}
        self.zeros = {m: torch.zeros(1) for m in MODALITIES}

    def test_weights_sum_to_one(self):
        _, alpha = ReliabilityFusion()(self.feats, self.ones, self.ones)
        self.assertAlmostEqual(sum(float(a) for a in alpha.values()), 1.0, places=5)

    def test_unavailable_modalities_get_zero_weight(self):
        avail = {"face": torch.ones(1), "body": torch.zeros(1), "sound": torch.ones(1)}
        _, alpha = ReliabilityFusion()(self.feats, avail, self.ones)
        self.assertAlmostEqual(float(alpha["body"]), 0.0, places=5)

    def test_all_zero_no_div0(self):
        Y, _ = ReliabilityFusion()(self.feats, self.zeros, self.ones)
        self.assertTrue(torch.isfinite(Y).all())

    def test_untrained_unavailable(self):
        out = FusionInference().predict(self.feats, self.ones, self.ones, 1.0)
        self.assertEqual(out["status"], "unavailable")
        self.assertIsNone(out["prediction"])

    def test_reviewed_runs_and_coverage_gate(self):
        net = ReliabilityFusion()
        ck = {"state_dict": net.state_dict(), "dims": {"face": 8, "body": 11, "sound": 6},
              "shared": 32, "n_out": 1, "reviewed": True}
        inf = FusionInference(ck)
        self.assertEqual(inf.predict(self.feats, self.ones, self.ones, 1.0)["status"], "available")
        self.assertEqual(inf.predict(self.feats, self.ones, self.ones, 0.1)["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
