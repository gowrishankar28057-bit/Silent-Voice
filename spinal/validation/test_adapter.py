"""Headless tests for the NeuroTwin adapter / spinal_infer validation + gating."""
import unittest
import numpy as np

from spinal.inference.adapter import spinal_infer, ChannelSchema
from spinal.signal_processing.simulate import simulate_window
from spinal.models.nstfnet import NSTFNet


class Validation(unittest.TestCase):
    def setUp(self):
        self.schema = ChannelSchema.default_37()
        self.ev, self.meta = simulate_window("evoked", seed=2)
        self.meta["channel_order"] = self.schema.names

    def test_untrained_unavailable_with_features(self):
        rec = spinal_infer(self.ev, self.meta, schema=self.schema)
        self.assertEqual(rec["status"], "unavailable")
        self.assertIsNone(rec["prediction"])
        self.assertIsNotNone(rec["features"]["band_power_mean"])
        self.assertIsNotNone(rec["quality"])

    def test_nan_rejected(self):
        bad = self.ev.copy(); bad[0, 0] = np.nan
        self.assertEqual(spinal_infer(bad, self.meta, schema=self.schema)["status"], "error")

    def test_channel_count_mismatch_rejected(self):
        self.assertEqual(spinal_infer(self.ev[:10], self.meta, schema=self.schema)["status"], "error")

    def test_channel_order_mismatch_rejected(self):
        meta = dict(self.meta); meta["channel_order"] = list(reversed(self.schema.names))
        self.assertEqual(spinal_infer(self.ev, meta, schema=self.schema)["status"], "error")

    def test_saturation_rejected(self):
        meta = {"source": "simulated", "saturated_fraction": 0.1}
        self.assertEqual(spinal_infer(self.ev, meta, schema=self.schema)["status"], "error")

    def test_missing_provenance_rejected(self):
        self.assertEqual(spinal_infer(self.ev, {}, schema=self.schema)["status"], "error")

    def test_invalid_source_rejected(self):
        meta = {"source": "measured-patient"}  # not in {live,recorded,simulated}
        self.assertEqual(spinal_infer(self.ev, meta, schema=self.schema)["status"], "error")


class ProvenanceSegregation(unittest.TestCase):
    def test_simulated_never_relabelled_measured(self):
        schema = ChannelSchema.default_37()
        ev, meta = simulate_window("evoked", seed=7)
        meta["channel_order"] = schema.names
        net = NSTFNet()
        ck = {"state_dict": net.state_dict(), "n_channels": 37, "hidden": 32,
              "reviewed": True, "validation": "synthetic"}
        rec = spinal_infer(ev, meta, checkpoint=ck, schema=schema,
                           standardizer=(np.zeros(37), np.ones(37) * 3))
        self.assertEqual(rec["source"], "simulated")          # stays simulated
        self.assertIn("SYNTHETIC-TRAINED", rec["note"])
        self.assertEqual(rec["status"], "available")


if __name__ == "__main__":
    unittest.main()
