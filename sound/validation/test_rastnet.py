"""Headless tests for RAST-Net and its 'unavailable' gating."""
import unittest
import torch
from sound.rastnet import RASTNet, RASTNetInference, KINDS, EVENTS, INPUT_DIM


class Net(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(2, 32, INPUT_DIM)
        self.q = torch.rand(2, 32)

    def test_all_kinds_forward(self):
        for k in KINDS:
            y = RASTNet(kind=k)(self.x, self.q)
            self.assertEqual(tuple(y.shape), (2, len(EVENTS)))
            self.assertTrue(torch.isfinite(y).all())

    def test_all_zero_quality_stable(self):
        y = RASTNet(kind="full")(self.x, torch.zeros(2, 32))
        self.assertTrue(torch.isfinite(y).all())

    def test_untrained_unavailable(self):
        out = RASTNetInference().predict(self.x[0], self.q[0])
        self.assertEqual(out["status"], "unavailable")
        self.assertIsNone(out["scores"])
        self.assertEqual(out["attribution"], "unknown")

    def test_reviewed_runs_and_gates(self):
        m = RASTNet()
        ck = {"state_dict": m.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
              "kind": "full", "events": EVENTS, "reviewed": True}
        inf = RASTNetInference(ck)
        good = inf.predict(self.x[0], torch.ones(32))
        self.assertEqual(good["status"], "available")
        self.assertEqual(set(good["scores"]), set(EVENTS))
        self.assertEqual(inf.predict(self.x[0], torch.zeros(32))["status"], "unavailable")

    def test_unreviewed_refused(self):
        m = RASTNet()
        self.assertFalse(RASTNetInference({"state_dict": m.state_dict(), "reviewed": False}).available)


if __name__ == "__main__":
    unittest.main()
