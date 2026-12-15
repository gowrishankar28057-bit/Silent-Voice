"""Tests for synthetic Body training and honest 'synthetic' labelling."""
import unittest
import numpy as np
import torch
from body.harmnet import HARMNet, HARMNetInference, INPUT_DIM
from body.record import observation
from body.respiratory import RespiratoryEstimate
from body.training.train import run


class SyntheticTrain(unittest.TestCase):
    def test_train_smoke(self):
        r = run(epochs=2, out="runs/_t_body.pt")
        self.assertTrue(0 <= r["test_accuracy"] <= 1)
        self.assertEqual(r["checkpoint"], "runs/_t_body.pt")

    def test_synthetic_label_surfaces(self):
        m = HARMNet()
        ck = {"state_dict": m.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
              "kind": "harmnet", "reviewed": True, "target": "synthetic_motion_event",
              "validation": "synthetic"}
        out = HARMNetInference(ck).predict(np.random.randn(20, INPUT_DIM).astype("float32"),
                                           q=np.ones(20, dtype="float32"))
        self.assertEqual(out["status"], "available")
        self.assertEqual(out["validation"], "synthetic")
        resp = RespiratoryEstimate("available", freq_hz=0.25, bpm=15.0, band=0.1,
                                   residual=0.0, irregularity=0.2, n_samples=200)
        motion = {"D": 0.1, "V": 0.3, "A": 0.1, "status": "available"}
        prox = {"status": "available", "proximity": 0.6, "persistent": True}
        rec = observation("t", 3000, resp, motion, prox, 0.05, 1.2, 0.7, harmnet_result=out)
        self.assertIsNotNone(rec["prediction"])
        self.assertEqual(rec["note"], "SYNTHETIC-TRAINED model, not clinically validated")


if __name__ == "__main__":
    unittest.main()
