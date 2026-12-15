"""Headless tests for the Body signal-processing core (numpy only)."""
import unittest
import numpy as np
from body.roi import abdominal_roi, L_SH, R_SH, L_HIP, R_HIP
from body.flow import signed_expansion, reference_subtract, SignedMotion
from body.respiratory import estimate
from body.proximity import proximity, ProximityTracker
from body.record import feature_row, observation
from body.respiratory import RespiratoryEstimate


def _landmarks():
    lm = np.zeros((33, 4)); lm[:, 3] = 1.0
    lm[L_SH] = [0.40, 0.30, 0, 1]; lm[R_SH] = [0.60, 0.30, 0, 1]
    lm[L_HIP] = [0.43, 0.60, 0, 1]; lm[R_HIP] = [0.57, 0.60, 0, 1]
    return lm


class Roi(unittest.TestCase):
    def test_roi_available(self):
        box, geo = abdominal_roi(_landmarks(), 640, 480)
        self.assertEqual(geo["status"], "available")
        self.assertTrue(box[0] < box[2] and box[1] < box[3])
        self.assertIn("abdomen_norm", geo)

    def test_roi_occluded(self):
        _, geo = abdominal_roi(np.zeros((33, 4)), 640, 480)
        self.assertEqual(geo["status"], "unavailable")


class Flow(unittest.TestCase):
    def setUp(self):
        H = W = 40
        yy, xx = np.mgrid[0:H, 0:W].astype(float)
        self.expand = np.stack([(xx - W / 2), (yy - H / 2)], -1) * 0.1

    def test_sign_of_divergence(self):
        E_pos, M = signed_expansion(self.expand)
        E_neg, _ = signed_expansion(-self.expand)
        self.assertGreater(E_pos, 0); self.assertLess(E_neg, 0); self.assertGreater(M, 0)

    def test_reference_subtract_removes_global(self):
        flow = self.expand + np.array([2.0, -1.0])  # add global drift
        ref = np.zeros(self.expand.shape[:2], bool); ref[:5, :] = True
        corrected = reference_subtract(flow, ref)
        self.assertLess(abs(np.median(corrected[..., 0][:5])), 1e-6)

    def test_integrator_reset_on_gap(self):
        sm = SignedMotion(); sm.update(0.0, 0.0)
        for i in range(1, 5):
            out = sm.update(0.5, 0.1 * i)
        self.assertEqual(out["status"], "available"); self.assertGreater(out["D"], 0)
        self.assertEqual(sm.update(1.0, 9.0)["status"], "reset")


class Respiratory(unittest.TestCase):
    def test_recovers_frequency(self):
        fs, f0 = 10.0, 0.25
        t = np.arange(0, 24, 1 / fs)
        s = np.sin(2 * np.pi * f0 * t)
        e = estimate(t, s)
        self.assertEqual(e.status, "available")
        self.assertAlmostEqual(e.freq_hz, f0, delta=0.03)
        self.assertAlmostEqual(e.bpm, 15.0, delta=2.0)

    def test_flat_unavailable(self):
        t = np.arange(0, 24, 0.1)
        self.assertEqual(estimate(t, np.zeros_like(t)).status, "unavailable")

    def test_too_short_unavailable(self):
        t = np.arange(0, 1, 0.1)
        self.assertEqual(estimate(t, np.sin(t)).status, "unavailable")


class Proximity(unittest.TestCase):
    def test_near_far(self):
        g_near, _ = proximity([[0.02, 0.70]], [0.0, 0.72])
        g_far, _ = proximity([[0.9, -0.5]], [0.0, 0.72])
        self.assertGreater(g_near, 0.9); self.assertLess(g_far, 0.05)

    def test_unavailable(self):
        self.assertEqual(proximity([], [0, 0.72]), (None, None))
        self.assertEqual(proximity([[0, 0]], None), (None, None))

    def test_persistence(self):
        tr = ProximityTracker()
        out = None
        for i in range(4):
            out = tr.update([[0.01, 0.71]], [0.0, 0.72], 0.1 * i)
        self.assertTrue(out["persistent"])


class Record(unittest.TestCase):
    def test_observation_untrained_prediction_is_null(self):
        resp = RespiratoryEstimate("available", freq_hz=0.25, bpm=15.0, band=0.1,
                                   residual=0.02, irregularity=0.3, n_samples=200)
        motion = {"D": 0.1, "V": 0.3, "A": 0.1, "status": "available"}
        prox = {"status": "available", "proximity": 0.8, "persistent": True}
        rec = observation("2026-12-15T04:00:00Z", 3000, resp, motion, prox, 0.05, 1.2, 0.7)
        self.assertEqual(rec["modality"], "body")
        self.assertEqual(rec["status"], "available")
        self.assertIsNone(rec["prediction"])            # untrained HARM-Net
        self.assertEqual(rec["features"]["breaths_per_min"], 15.0)
        self.assertEqual(len(feature_row(resp, motion, prox, 0.05, 1.2, 0.7)), 11)

    def test_unavailable_when_no_signal(self):
        resp = RespiratoryEstimate("unavailable", reason="x")
        motion = {"D": 0.0, "V": 0.0, "A": 0.0, "status": "reset"}
        prox = {"status": "unavailable", "proximity": None}
        rec = observation("2026-12-15T04:00:00Z", 3000, resp, motion, prox, 0.0, 0.0, 0.1)
        self.assertEqual(rec["status"], "unavailable")
        self.assertIsNone(rec["features"])


if __name__ == "__main__":
    unittest.main()
