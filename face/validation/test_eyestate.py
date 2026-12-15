"""Headless tests for the blink vs sustained eye-closure discriminator."""
import unittest
from face.eyestate import EyeClosureState, label, OPEN, CLOSING, SUSTAINED, UNAVAILABLE


class Eyes(unittest.TestCase):
    def setUp(self):
        self.e = EyeClosureState()

    def test_open(self):
        self.assertEqual(self.e.push(0.1, 0.0).state, OPEN)

    def test_blink_detected(self):
        self.e.push(0.1, 0.0)
        self.assertEqual(self.e.push(0.9, 0.10).state, CLOSING)
        r = self.e.push(0.05, 0.30)  # 0.20s closure then reopen
        self.assertEqual(r.state, OPEN)
        self.assertEqual(r.event, "blink")
        self.assertEqual(label(r), "Blink")

    def test_sustained_closure(self):
        self.e.push(0.1, 0.0)
        self.e.push(0.9, 0.50)
        self.assertEqual(self.e.push(0.9, 0.80).state, CLOSING)   # 0.30s, below sustained_min
        self.assertEqual(self.e.push(0.9, 1.20).state, SUSTAINED)  # 0.70s held
        r = self.e.push(0.05, 1.40)  # 0.90s total -> reopen, NOT a blink
        self.assertEqual(r.state, OPEN)
        self.assertIsNone(r.event)

    def test_hysteresis_no_flicker(self):
        # A value between open_below(0.35) and close_on(0.50) must not toggle state.
        self.e.push(0.1, 0.0)
        self.assertEqual(self.e.push(0.42, 0.10).state, OPEN)   # below close_on -> stays open
        self.e.push(0.9, 0.20)                                  # now closed
        self.assertEqual(self.e.push(0.42, 0.30).state, CLOSING)  # above open_below -> stays closed

    def test_gap_resets_clock(self):
        self.e.push(0.9, 0.0)
        # A long gap (> reset_gap) should restart the closure clock, not report sustained.
        self.assertEqual(self.e.push(0.9, 5.0).state, CLOSING)

    def test_invalid_is_unavailable(self):
        self.assertEqual(self.e.push(float("nan"), 0.0).state, UNAVAILABLE)
        self.assertEqual(self.e.push(1.5, 0.1).state, UNAVAILABLE)
        self.assertEqual(self.e.push(None, 0.2).state, UNAVAILABLE)


if __name__ == "__main__":
    unittest.main()
