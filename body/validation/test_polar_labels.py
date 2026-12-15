"""Tests for the corrected POLAR posture label contract + defect guard."""
import unittest

from body.preprocessing.polar_labels import (
    posture_from_archive_id, is_corrupted_mapping, assert_posture_not_pain_target,
    ARCHIVE_ID_TO_POSTURE, CORRUPTED_ID_TO_LABEL, POSTURE_LABELS)


class PolarLabels(unittest.TestCase):
    def test_verified_mapping(self):
        self.assertEqual(posture_from_archive_id(8), "lying")
        self.assertEqual(posture_from_archive_id(2), "sitting")
        self.assertEqual(posture_from_archive_id(7), "standing")
        self.assertEqual(set(ARCHIVE_ID_TO_POSTURE.values()), set(POSTURE_LABELS))

    def test_rejects_corrupted_ids(self):
        with self.assertRaises(ValueError):
            posture_from_archive_id(4)          # historical 'walk'
        with self.assertRaises(ValueError):
            posture_from_archive_id(6)          # historical 'bendover'

    def test_detects_corrupted_mapping(self):
        self.assertTrue(is_corrupted_mapping(CORRUPTED_ID_TO_LABEL))
        self.assertFalse(is_corrupted_mapping(ARCHIVE_ID_TO_POSTURE))

    def test_posture_not_pain_target(self):
        self.assertTrue(assert_posture_not_pain_target("posture_class"))
        for bad in ("pain_score", "distress_level", "nociception"):
            with self.assertRaises(ValueError):
                assert_posture_not_pain_target(bad)


if __name__ == "__main__":
    unittest.main()
