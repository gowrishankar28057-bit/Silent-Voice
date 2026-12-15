"""Headless tests for the shared-camera FacePipeline (injectable, no devices)."""
import unittest
import numpy as np

from face.inference.pipeline import FacePipeline, FACE_FUSION_DIM


class Pipeline(unittest.TestCase):
    def test_no_face_unavailable(self):
        pipe = FacePipeline(assess_fn=lambda f: ("no face", 0.0, None))
        rec = pipe.step(np.zeros((120, 160, 3), np.uint8))
        self.assertEqual(rec["modality"], "face")
        self.assertEqual(rec["status"], "unavailable")
        self.assertIsNone(rec["prediction"])

    def test_model_unavailable_abstains(self):
        pipe = FacePipeline()            # no assess_fn, no checkpoints here
        pipe.available = False
        rec = pipe.step(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(rec["status"], "unavailable")

    def test_available_emits_fusion_vector(self):
        rng = np.random.default_rng(0)
        emb = rng.standard_normal(512)
        pipe = FacePipeline(assess_fn=lambda f: ("ready", 0.75, emb))
        rec = pipe.step(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(rec["status"], "available")
        self.assertEqual(len(rec["features"]["fusion_vector"]), FACE_FUSION_DIM)
        self.assertEqual(rec["quality"], 0.75)
        self.assertIsNone(rec["prediction"])      # no learned pain score in the stream

    def test_temporal_activity_zero_on_first_then_nonzero(self):
        rng = np.random.default_rng(1)
        e1 = rng.standard_normal(512)
        e2 = rng.standard_normal(512)
        seq = [("ready", 0.8, e1), ("ready", 0.8, e2)]
        pipe = FacePipeline(assess_fn=lambda f: seq.pop(0))
        r1 = pipe.step(np.zeros((480, 640, 3), np.uint8))
        r2 = pipe.step(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(r1["features"]["fusion_vector"][7], 0.0)   # first frame: no prev
        self.assertGreater(r2["features"]["fusion_vector"][7], 0.0)  # activity measured

    def test_degenerate_embedding_unavailable(self):
        pipe = FacePipeline(assess_fn=lambda f: ("ready", 0.9, np.zeros(512)))
        rec = pipe.step(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(rec["status"], "unavailable")   # zero-norm embedding


if __name__ == "__main__":
    unittest.main()
