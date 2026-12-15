"""NeuroTwin spinal replay provider (mode B). Deterministic, device-free.

virtual hammer -> simulate_window (labelled synthetic ESG, or authorized recorded)
-> amplifier/ADC roundtrip (raw / amplified / reconstructed stages) -> spinal_infer
(NSTF-Net or 'unavailable') -> spinal record. The reconstructed tensor is what is
fed to the model, so a changed input provably changes the output (never hard-coded).

The demo monitor alert is driven by an EXPLICIT scenario rule ('evoked' window =>
qualifying), clearly separate from the trained score. The simulated region is a
schematic animation coordinate, not model-localized anatomy. Provenance stays
'simulated' (or 'recorded'); it is never relabelled measured/live.
"""
import os
import numpy as np

from spinal.signal_processing.simulate import (simulate_window, amplifier_adc_roundtrip,
                                               EVOKED_CHANNELS, N_CH)
from spinal.inference.adapter import spinal_infer, ChannelSchema

CHECKPOINT_PATH = os.path.join("runs", "spinal_nstfnet_synth.pt")


def load_synth_checkpoint(path=CHECKPOINT_PATH, device="cpu"):
    """Load the locally-trained SYNTHETIC checkpoint if present (gitignored).
    Returns (checkpoint_dict, standardizer(mu,sigma)) or (None, None)."""
    if not os.path.exists(path):
        return None, None
    import torch
    c = torch.load(path, map_location=device, weights_only=True)
    std = None
    if "standardizer" in c:
        std = (np.array(c["standardizer"]["mu"]), np.array(c["standardizer"]["sigma"]))
    return c, std


def _downsample(x, n=120):
    x = np.asarray(x, dtype=float)
    if len(x) <= n:
        return [round(float(v), 4) for v in x]
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    return [round(float(v), 4) for v in x[idx]]


class SpinalReplay:
    def __init__(self, use_checkpoint=True, gain=1000.0, schema=None):
        self.gain = gain
        self.schema = schema or ChannelSchema.default_37()
        self.checkpoint, self.standardizer = (load_synth_checkpoint()
                                              if use_checkpoint else (None, None))

    def model_state(self):
        if self.checkpoint is None:
            return "unavailable (no reviewed checkpoint; measured features only)"
        val = self.checkpoint.get("validation")
        return f"loaded ({val}-trained; not clinical)" if val else "loaded"

    def step(self, condition="evoked", trial="T001", source="simulated",
             corrupt=False, seed=None):
        event_id = f"{trial}-{condition}"
        seed = seed if seed is not None else (abs(hash(event_id)) % 10000)
        micro, meta = simulate_window(condition, n_channels=N_CH, seed=seed,
                                      event_id=event_id, trial=trial)
        counts, sat, recon, stages = amplifier_adc_roundtrip(micro, gain=self.gain)
        if corrupt:                                   # corrupted-input demo
            recon = recon.copy(); recon[0, 0] = np.nan
        meta_infer = dict(meta)
        meta_infer.update({"source": source, "channel_order": self.schema.names,
                           "saturated_fraction": stages["saturated_fraction"],
                           "units": "microvolt", "fs": meta["fs"]})
        rec = spinal_infer(recon, meta_infer, checkpoint=self.checkpoint,
                           schema=self.schema, standardizer=self.standardizer)
        ch = EVOKED_CHANNELS[0]
        volts = micro[ch] * 1e-6 * self.gain
        wf = {"raw_uv": _downsample(micro[ch]), "amplified_v": _downsample(volts),
              "recon_uv": _downsample(recon[ch] if not corrupt else micro[ch]),
              "n": micro.shape[1]}
        # explicit demo scenario rule (NOT the trained model)
        scenario_qualifying = (condition == "evoked") and not corrupt
        return {
            "event_id": event_id, "trial": trial, "condition": condition,
            "source": source, "shape": list(micro.shape),
            "model_state": self.model_state(),
            "adc_stages": stages,
            "waveform": wf,
            "record": rec,
            "scenario": {"qualifying": scenario_qualifying,
                         "score": 1.0 if scenario_qualifying else 0.0,
                         "basis": "demo scenario rule (synthetic label), not a clinical model",
                         "region_label": meta["region_label"]},
        }


if __name__ == "__main__":
    rp = SpinalReplay(use_checkpoint=False)
    ev = rp.step("evoked")
    ct = rp.step("control")
    # tensor propagation: different conditions -> different band features (not hard-coded)
    assert ev["record"]["features"]["band_power_mean"] != ct["record"]["features"]["band_power_mean"]
    assert ev["scenario"]["qualifying"] and not ct["scenario"]["qualifying"]
    assert ev["record"]["source"] == "simulated"
    assert ev["adc_stages"]["saturated_fraction"] == 0.0
    # corrupted input -> record rejected as error
    bad = rp.step("evoked", corrupt=True)
    assert bad["record"]["status"] == "error"
    # model unavailable without checkpoint, but features present
    assert ev["record"]["status"] == "unavailable" and ev["record"]["features"]
    print("PASS replay  propagation ok; model_state=%s" % rp.model_state())
