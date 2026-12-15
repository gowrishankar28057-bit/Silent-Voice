"""Headless tests for the HARM-Net candidate and its 'unavailable' gating."""
import unittest
import torch
from body.harmnet import HARMNet, HARMNetInference, KINDS, INPUT_DIM


class Net(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(2, 20, INPUT_DIM)
        self.q = torch.rand(2, 20)

    def test_all_kinds_forward(self):
        for k in KINDS:
            y = HARMNet(kind=k)(self.x, self.q)
            self.assertEqual(tuple(y.shape), (2,))
            self.assertTrue(torch.isfinite(y).all())

    def test_attention_handles_all_zero_quality(self):
        y = HARMNet(kind="harmnet")(self.x, torch.zeros(2, 20))
        self.assertTrue(torch.isfinite(y).all())  # no divide-by-zero

    def test_untrained_is_unavailable(self):
        out = HARMNetInference().predict(self.x[0], self.q[0])
        self.assertEqual(out["status"], "unavailable")
        self.assertIsNone(out["prediction"])

    def test_reviewed_checkpoint_runs_and_gates(self):
        m = HARMNet()
        ckpt = {"state_dict": m.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
                "kind": "harmnet", "reviewed": True, "target": "demo_event"}
        inf = HARMNetInference(ckpt)
        good = inf.predict(self.x[0], torch.ones(20))
        self.assertEqual(good["status"], "available")
        self.assertIsInstance(good["prediction"], float)
        low = inf.predict(self.x[0], torch.zeros(20))      # quality gate
        self.assertEqual(low["status"], "unavailable")

    def test_unreviewed_checkpoint_refused(self):
        m = HARMNet()
        ckpt = {"state_dict": m.state_dict(), "reviewed": False}
        self.assertFalse(HARMNetInference(ckpt).available)


if __name__ == "__main__":
    unittest.main()
