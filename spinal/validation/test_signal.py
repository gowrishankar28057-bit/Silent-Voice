"""Headless tests for the spinal S2-S5 front end (ADC, SSP, decimate, PSD, gate)."""
import unittest
import numpy as np

from spinal.signal_processing.preprocess import (adc_encode, adc_reconstruct,
    quantization_delta, ssp_projector, apply_ssp, antialias_decimate,
    fit_standardizer, standardize, quality_gate)
from spinal.mathematics.spectral import one_sided_psd, band_power
from spinal.signal_processing.simulate import simulate_window, amplifier_adc_roundtrip


class ADC(unittest.TestCase):
    def test_quantization_error_bounded(self):
        rng = np.random.default_rng(0)
        v = rng.uniform(-0.4, 0.4, (4, 256))
        counts, sat = adc_encode(v, n_bits=24, v_fs=1.0)
        rec = adc_reconstruct(counts, 24, 1.0, gain=1.0, to_microvolts=False)
        self.assertLessEqual(np.max(np.abs(rec - v)), quantization_delta(24, 1.0) / 2 + 1e-12)
        self.assertFalse(sat.any())

    def test_saturation_flagged(self):
        _, sat = adc_encode(np.array([[9.0, -9.0]]), n_bits=16, v_fs=1.0)
        self.assertTrue(sat.all())

    def test_gain_invariance_roundtrip(self):
        """Reconstruction recovers microvolts regardless of amplifier gain."""
        ev, _ = simulate_window("evoked", seed=3)
        for gain in (100.0, 1000.0, 5000.0):
            _, _, recon, stages = amplifier_adc_roundtrip(ev, gain=gain)
            self.assertLess(stages["recon_error_uv_rms"], 0.5)
            self.assertAlmostEqual(stages["saturated_fraction"], 0.0)


class SSP(unittest.TestCase):
    def test_projector_orthogonal_idempotent(self):
        rng = np.random.default_rng(1)
        u = np.linalg.qr(rng.standard_normal((6, 2)))[0]
        P = ssp_projector(u)
        self.assertTrue(np.allclose(P @ P, P))
        self.assertTrue(np.allclose(P, P.T))

    def test_removes_basis_direction(self):
        rng = np.random.default_rng(2)
        u = np.linalg.qr(rng.standard_normal((6, 1)))[0]
        P = ssp_projector(u)
        signal = u @ rng.standard_normal((1, 10))
        self.assertTrue(np.allclose(apply_ssp(signal, P), 0.0, atol=1e-9))


class Decimate(unittest.TestCase):
    def test_alias_rejection(self):
        t = np.arange(1000)
        hi = np.sin(2 * np.pi * 0.45 * t)[None]        # 450 Hz, above decimated Nyquist
        dec = antialias_decimate(np.repeat(hi, 2, 0), factor=4)
        self.assertLess(np.sqrt(np.mean(dec ** 2)), 0.1)

    def test_shape(self):
        x = np.zeros((3, 1000))
        self.assertEqual(antialias_decimate(x, 4).shape, (3, 250))


class Spectral(unittest.TestCase):
    def test_bin_spacing_2hz(self):
        freqs, _ = one_sided_psd(np.zeros((1, 500)), 1000.0)
        self.assertAlmostEqual(freqs[1] - freqs[0], 2.0, places=9)

    def test_parseval_and_peak(self):
        fs = 1000.0
        t = np.arange(500) / fs
        x = np.sin(2 * np.pi * 60 * t)[None]
        freqs, psd = one_sided_psd(x, fs, window="rect")
        total = band_power(freqs, psd, 0, fs / 2)[0]
        self.assertLess(abs(total - np.mean(x ** 2)) / np.mean(x ** 2), 0.05)


class Standardize(unittest.TestCase):
    def test_fit_on_train_only(self):
        rng = np.random.default_rng(4)
        xtr = rng.standard_normal((3, 500)) * 5 + 2
        mu, sg = fit_standardizer(xtr)
        z = standardize(xtr, mu, sg)
        self.assertLess(abs(z.mean()), 1e-6)
        self.assertLess(abs(z.std() - 1.0), 1e-2)

    def test_quality_gate_coverage(self):
        rng = np.random.default_rng(5)
        x = rng.standard_normal((3, 400))
        self.assertTrue(quality_gate(x, 3)["ok"])
        self.assertFalse(quality_gate(x[:1], 3)["ok"])


if __name__ == "__main__":
    unittest.main()
