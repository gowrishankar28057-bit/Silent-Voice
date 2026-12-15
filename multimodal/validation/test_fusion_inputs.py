"""Tests for real fusion-input assembly and the repaired IntegratedProvider path."""
import unittest
import numpy as np
import torch

from multimodal.features import fusion_inputs, record_vector, DIMS
from multimodal.fusion import ReliabilityFusion
from multimodal.server import IntegratedProvider


def _rec(status="available", quality=0.8, features=None):
    return {"status": status, "quality": quality, "features": features}


class FusionInputs(unittest.TestCase):
    def test_dims_and_masks(self):
        aligned = {
            "face": {"record": _rec(features={"fusion_vector": [0.1] * 8}), "stale": False},
            "body": {"record": _rec(features={"breaths_per_min": 15, "E": 0.2}), "stale": False},
            "sound": {"record": _rec("unavailable", None, None), "stale": True},
            "spinal": {"record": None, "stale": True},
        }
        feats, avail, qual, cov = fusion_inputs(aligned)
        self.assertEqual(feats["face"].shape, (8,))
        self.assertEqual(feats["body"].shape, (11,))
        self.assertEqual(avail["face"], 1.0)
        self.assertEqual(avail["sound"], 0.0)
        self.assertEqual(avail["spinal"], 0.0)
        self.assertEqual(qual["sound"], 0.0)
        self.assertAlmostEqual(cov, 0.5)

    def test_stale_marks_unavailable(self):
        aligned = {"face": {"record": _rec(), "stale": True}}
        _, avail, _, cov = fusion_inputs(aligned, dims={"face": 8})
        self.assertEqual(avail["face"], 0.0)
        self.assertEqual(cov, 0.0)

    def test_record_vector_pads_and_truncates(self):
        self.assertEqual(record_vector({"features": {"a": 1.0}, "quality": 0.5}, 8).shape, (8,))
        long = {"features": {"v": list(range(20))}, "quality": 0.5}
        self.assertEqual(record_vector(long, 6).shape, (6,))

    def test_nonfinite_scrubbed(self):
        v = record_vector({"features": {"x": float("nan"), "y": float("inf")}, "quality": 1.0}, 4)
        self.assertTrue(np.isfinite(v).all())


class ProviderWiring(unittest.TestCase):
    def test_provider_feeds_real_inputs_no_crash(self):
        """Inject records into the provider's synchronizer and call it: face/body/
        sound all present, fusion attempted with real inputs (unavailable w/o ckpt)."""
        prov = IntegratedProvider(device=0)
        for m, dim in prov.dims.items():
            prov.sync.add(m, {"status": "available", "quality": 0.7,
                              "features": {"fusion_vector": [0.1] * dim}})
        out = prov()
        self.assertEqual(out["modality"], "multimodal")
        self.assertIn("face", out["modalities"])
        self.assertEqual(out["fusion_status"], "unavailable")   # no reviewed checkpoint

    def test_provider_runs_reviewed_checkpoint(self):
        prov = IntegratedProvider(device=0)
        net = ReliabilityFusion({m: prov.dims[m] for m in prov.dims})
        ck = {"state_dict": net.state_dict(), "dims": dict(prov.dims), "shared": 32,
              "n_out": 1, "reviewed": True, "validation": "synthetic"}
        from multimodal.fusion import FusionInference
        prov.fusion = FusionInference(ck)
        for m, dim in prov.dims.items():
            prov.sync.add(m, {"status": "available", "quality": 0.9,
                              "features": {"fusion_vector": [0.2] * dim}})
        out = prov()
        self.assertEqual(out["fusion_status"], "available")
        self.assertIsNotNone(out["fusion_weights"])


if __name__ == "__main__":
    unittest.main()
