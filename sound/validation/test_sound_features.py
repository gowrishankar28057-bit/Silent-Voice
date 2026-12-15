"""Headless tests for the Sound front end (numpy only)."""
import unittest
import numpy as np
from sound.features import (log_mel, descriptors, frame_quality, mel_filterbank,
                            N_MELS, FS, WIN_S)
from sound.record import observation


def _tone(hz=200.0, amp=0.4, dur=WIN_S):
    t = np.arange(0, dur, 1.0 / FS)
    return amp * np.sin(2 * np.pi * hz * t)


class Features(unittest.TestCase):
    def test_filterbank_shape(self):
        fb = mel_filterbank()
        self.assertEqual(fb.shape[0], N_MELS)
        self.assertTrue((fb >= 0).all())

    def test_logmel_shape(self):
        lm = log_mel(_tone())
        self.assertEqual(lm.shape[1], N_MELS)
        self.assertGreater(lm.shape[0], 50)

    def test_f0_recovery(self):
        d = descriptors(_tone(200.0))
        self.assertAlmostEqual(d["f0"], 200.0, delta=10.0)
        self.assertGreater(d["hnr"], 0.0)

    def test_silence(self):
        d = descriptors(np.zeros(int(FS * WIN_S)))
        self.assertEqual(d["f0"], 0.0)
        self.assertEqual(d["rms"], 0.0)

    def test_quality_bounds_and_length(self):
        x = _tone()
        q = frame_quality(x)
        self.assertEqual(q.shape[0], log_mel(x).shape[0])
        self.assertTrue((q >= 0).all() and (q <= 1).all())


class Record(unittest.TestCase):
    def test_observation_untrained(self):
        d = descriptors(_tone(200.0))
        rec = observation("2026-12-15T04:00:00Z", 2000, d, 0.7)
        self.assertEqual(rec["modality"], "sound")
        self.assertEqual(rec["status"], "available")
        self.assertIsNone(rec["prediction"])        # untrained RAST-Net
        self.assertEqual(rec["attribution"], "unknown")
        self.assertAlmostEqual(rec["features"]["f0_hz"], 200.0, delta=10.0)


if __name__ == "__main__":
    unittest.main()
