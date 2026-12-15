"""Headless tests for NSTF-Net (S6-S10), its gating, and the classical baseline."""
import unittest
import numpy as np
import torch

from spinal.models.nstfnet import (NSTFNet, NSTFNetInference, ClassicalBaseline,
                                    N_CHANNELS, N_SAMPLES)


class Architecture(unittest.TestCase):
    def setUp(self):
        self.z = torch.randn(2, N_CHANNELS, N_SAMPLES)

    def test_forward_shape_and_finite(self):
        logits = NSTFNet()(self.z)
        self.assertEqual(tuple(logits.shape), (2,))
        self.assertTrue(torch.isfinite(logits).all())

    def test_channel_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            NSTFNet()(torch.randn(2, 10, N_SAMPLES))

    def test_attention_sums_to_one(self):
        with torch.no_grad():
            _, alpha = NSTFNet()(self.z, return_attention=True)
        self.assertAlmostEqual(float(alpha[0].sum()), 1.0, places=5)

    def test_mask_excludes_invalid_steps(self):
        net = NSTFNet()
        with torch.no_grad():
            _, a = net(self.z, return_attention=True)
            tp = a.shape[1]
            mask = torch.ones(2, tp)
            mask[:, tp // 2:] = 0
            _, a2 = net(self.z, mask, return_attention=True)
        self.assertLess(float(a2[0, tp // 2:].sum()), 1e-5)

    def test_backward(self):
        NSTFNet()(self.z).sum().backward()  # no exception

    def test_param_count_small(self):
        self.assertLess(NSTFNet().n_parameters(), 60000)  # small-data appropriate


class Baseline(unittest.TestCase):
    def test_separates_two_classes(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0, 1, (40, 3)), rng.normal(2, 1, (40, 3))])
        y = np.r_[np.zeros(40), np.ones(40)]
        base = ClassicalBaseline().fit(X, y)
        acc = ((base.predict_proba(X) > 0.5) == y).mean()
        self.assertGreater(acc, 0.9)


class Gating(unittest.TestCase):
    def setUp(self):
        self.z = torch.randn(1, N_CHANNELS, N_SAMPLES)
        self.net = NSTFNet()
        self.ck = {"state_dict": self.net.state_dict(), "n_channels": N_CHANNELS,
                   "hidden": 32, "reviewed": True, "validation": "synthetic"}

    def test_untrained_unavailable(self):
        self.assertEqual(NSTFNetInference().predict(self.z[0])["status"], "unavailable")

    def test_unreviewed_checkpoint_unavailable(self):
        ck = dict(self.ck); ck["reviewed"] = False
        self.assertEqual(NSTFNetInference(ck).predict(self.z[0])["status"], "unavailable")

    def test_reviewed_available(self):
        out = NSTFNetInference(self.ck).predict(self.z[0])
        self.assertEqual(out["status"], "available")
        self.assertEqual(out["validation"], "synthetic")

    def test_all_invalid_mask_abstains(self):
        tp = N_SAMPLES // 4
        self.assertEqual(
            NSTFNetInference(self.ck).predict(self.z[0], mask=np.zeros(tp))["status"],
            "unavailable")


if __name__ == "__main__":
    unittest.main()
