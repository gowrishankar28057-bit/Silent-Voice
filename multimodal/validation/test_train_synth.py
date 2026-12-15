"""Tests for synthetic fusion training and honest 'synthetic' labelling."""
import unittest
import torch
from multimodal.fusion import ReliabilityFusion, FusionInference, MODALITIES
from multimodal.aggregator import combine
from multimodal.training.train import run
from multimodal.training.synth import DIMS


class SyntheticFusion(unittest.TestCase):
    def test_train_smoke_and_fusion_benefit(self):
        r = run(epochs=15, out="runs/_t_fusion.pt")
        acc = r["accuracy_by_coverage"]
        self.assertTrue(0 <= acc["all3"] <= 1)
        # trimodal should be at least as good as the worst single modality.
        self.assertGreaterEqual(acc["all3"], min(acc[m] for m in MODALITIES) - 1e-6)

    def test_synthetic_label_surfaces(self):
        net = ReliabilityFusion(DIMS, shared=32)
        ck = {"state_dict": net.state_dict(), "dims": DIMS, "shared": 32, "n_out": 1,
              "reviewed": True, "validation": "synthetic"}
        feats = {m: torch.randn(1, d) for m, d in DIMS.items()}
        ones = {m: torch.ones(1) for m in MODALITIES}
        out = FusionInference(ck).predict(feats, ones, ones, 1.0)
        self.assertEqual(out["status"], "available")
        self.assertEqual(out["validation"], "synthetic")
        aligned = {m: {"record": {"status": "available", "quality": 0.7, "prediction": None},
                       "age_s": 0.05, "stale": False} for m in MODALITIES}
        rec = combine(aligned, fusion_result=out)
        self.assertIsNotNone(rec["prediction"])
        self.assertEqual(rec["note"], "SYNTHETIC-TRAINED fusion, not clinically validated")


if __name__ == "__main__":
    unittest.main()
