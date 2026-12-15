"""Tests for synthetic Sound labelling (training runs via `-m sound.train`)."""
import unittest
import torch
from sound.rastnet import RASTNet, RASTNetInference, EVENTS, INPUT_DIM
from sound.record import observation
from sound.features import descriptors
import numpy as np


class SyntheticLabel(unittest.TestCase):
    def test_synthetic_label_surfaces(self):
        m = RASTNet()
        ck = {"state_dict": m.state_dict(), "input_dim": INPUT_DIM, "hidden": 48,
              "kind": "full", "events": list(EVENTS), "reviewed": True, "validation": "synthetic"}
        out = RASTNetInference(ck).predict(torch.randn(32, INPUT_DIM), q=torch.ones(32))
        self.assertEqual(out["status"], "available")
        self.assertEqual(out["validation"], "synthetic")
        self.assertEqual(set(out["scores"]), set(EVENTS))
        d = {"rms": 0.1, "centroid": 300.0, "f0": 200.0, "hnr": 5.0, "duration": 0.4, "recurrence": 2}
        rec = observation("t", 2000, d, 0.7, rast_result=out)
        self.assertIsNotNone(rec["prediction"])
        self.assertEqual(rec["note"], "SYNTHETIC-TRAINED model, not clinically validated")


if __name__ == "__main__":
    unittest.main()
