"""Headless tests for the versioned PSPI 0-16 contract (numpy only)."""
import unittest
import numpy as np
from face.pspi_contract import (
    anatomical_prior, rescale_legacy, in_contract, PSPI_MAX, LEGACY_PSPI_MAX)


class Contract(unittest.TestCase):
    def test_prior_examples(self):
        self.assertEqual(anatomical_prior([0, 0, 0, 0, 0, 0]), 0.0)
        self.assertEqual(anatomical_prior([5, 5, 5, 5, 5, 1]), PSPI_MAX)
        self.assertEqual(anatomical_prior([2, 3, 4, 1, 2, 1]), 9.0)

    def test_prior_batched(self):
        batch = np.array([[0, 0, 0, 0, 0, 0], [2, 3, 4, 1, 2, 1]])
        self.assertTrue(np.array_equal(anatomical_prior(batch), np.array([0.0, 9.0])))

    def test_prior_shape_guard(self):
        with self.assertRaises(ValueError):
            anatomical_prior([1, 2, 3])

    def test_rescale_legacy_15_to_16(self):
        self.assertEqual(rescale_legacy(LEGACY_PSPI_MAX), PSPI_MAX)
        self.assertEqual(rescale_legacy(7.5), 8.0)
        self.assertAlmostEqual(float(rescale_legacy(0.0)), 0.0)

    def test_rescale_guard(self):
        with self.assertRaises(ValueError):
            rescale_legacy(1.0, from_max=0.0)

    def test_in_contract(self):
        self.assertTrue(in_contract(0.0) and in_contract(PSPI_MAX) and in_contract(9.0))
        self.assertFalse(in_contract(16.5))
        self.assertFalse(in_contract(-0.1))
        self.assertFalse(in_contract(float("nan")))


if __name__ == "__main__":
    unittest.main()
