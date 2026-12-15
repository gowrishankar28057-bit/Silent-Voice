"""NeuroTwin virtual hardware (S1 acquisition model + S2 amplifier/ADC forward).

Produces LABELLED SYNTHETIC spinal-region windows through software only -- no
circuit is connected to a person. Per NSTF_FORMULAS.md S1:

    x_i(t) = s_i(t) + c_i(t) + m_i(t) + n_i(t)

a MODEL of components (spinal-region evoked, cardiac, muscle/motion, noise), not
separable ground truth. Two labelled conditions are generated for demonstration:
  * 'evoked'  -- a transient deflection at an event-relative latency in ESG-like
                 channels (schematic virtual-hammer response),
  * 'control' -- a pre-event / no-stimulus temporal control (NOT a pain-free
                 label).
The stimulus region is a schematic animation coordinate, never model-localized
anatomy. Every window carries simulated provenance, an event id and a trial id.
"""
import numpy as np

from spinal.signal_processing.preprocess import adc_encode, adc_reconstruct

FS = 1000.0
WINDOW_MS = 500
N_CH = 37
EVOKED_CHANNELS = (10, 11, 12, 13, 14)       # schematic ESG subset (not anatomy)


def simulate_window(condition="evoked", n_channels=N_CH, fs=FS, window_ms=WINDOW_MS,
                    seed=0, amp_uv=8.0, event_id="sim-0001", trial="T001"):
    """Return (microvolts [C,T], meta). Calibrated µV, simulated provenance."""
    if condition not in ("evoked", "control"):
        raise ValueError("condition must be 'evoked' or 'control'")
    rng = np.random.default_rng(seed)
    t_n = int(fs * window_ms / 1000.0)
    t = np.arange(t_n) / fs
    # c: cardiac ~1.2 Hz low-amplitude common component
    cardiac = 3.0 * np.sin(2 * np.pi * 1.2 * t)[None]
    # m: muscle/motion broadband (channel-coloured)
    muscle = rng.standard_normal((n_channels, t_n)) * 1.5
    # n: sensor noise
    noise = rng.standard_normal((n_channels, t_n)) * 0.8
    # s: spinal-region evoked transient (only in 'evoked'), event-relative latency
    spinal = np.zeros((n_channels, t_n))
    if condition == "evoked":
        latency = int(0.05 * fs)                 # 50 ms post-event
        width = max(1, int(0.015 * fs))
        kernel = np.exp(-0.5 * ((np.arange(t_n) - latency) / width) ** 2)
        deflection = amp_uv * (kernel - 0.6 * np.roll(kernel, width))  # biphasic
        for ch in EVOKED_CHANNELS:
            if ch < n_channels:
                spinal[ch] = deflection
    micro = spinal + cardiac + muscle + noise
    meta = {
        "source": "simulated", "condition": condition, "event_id": event_id,
        "trial": trial, "fs": fs, "window_ms": window_ms,
        "channels": n_channels, "units": "microvolt",
        "evoked_channels": list(EVOKED_CHANNELS) if condition == "evoked" else [],
        "region_label": "schematic-C7 (animation coordinate, not localized)",
        "provenance": "NeuroTwin virtual hardware (software simulation); no patient",
        "label_note": "SYNTHETIC; 'control' is a temporal control, not pain-free",
    }
    return micro.astype(np.float64), meta


def amplifier_adc_roundtrip(micro, gain=1000.0, offset=0.0, n_bits=24, v_fs=1.0):
    """S2 forward+inverse demo: µV -> volts (G) -> ADC counts -> reconstructed µV.

    Returns (counts, saturated_mask, reconstructed_microvolts, stages). Lets the
    replay UI show raw/amplified/ADC/reconstructed stages and verify the tensor
    actually propagates (never hard-coded)."""
    micro = np.asarray(micro, dtype=np.float64)
    volts = micro * 1e-6 * gain + offset
    counts, sat = adc_encode(volts, n_bits=n_bits, v_fs=v_fs)
    recon = adc_reconstruct(counts, n_bits=n_bits, v_fs=v_fs, gain=gain,
                            offset=offset, to_microvolts=True)
    stages = {"raw_microvolt_rms": float(np.sqrt(np.mean(micro ** 2))),
              "amplified_volt_rms": float(np.sqrt(np.mean(volts ** 2))),
              "saturated_fraction": float(np.mean(sat)),
              "recon_error_uv_rms": float(np.sqrt(np.mean((recon - micro) ** 2)))}
    return counts, sat, recon, stages


if __name__ == "__main__":
    ev, m = simulate_window("evoked", seed=1)
    ct, m2 = simulate_window("control", seed=1)
    assert ev.shape == (N_CH, int(FS * WINDOW_MS / 1000))
    # evoked condition carries more energy in the evoked channels than control
    e_ev = np.mean(ev[list(EVOKED_CHANNELS)] ** 2)
    e_ct = np.mean(ct[list(EVOKED_CHANNELS)] ** 2)
    assert e_ev > e_ct, (e_ev, e_ct)
    assert m["source"] == "simulated" and "SYNTHETIC" in m["label_note"]
    counts, sat, recon, stages = amplifier_adc_roundtrip(ev, gain=1000.0)
    assert stages["recon_error_uv_rms"] < 0.5, stages      # clean reconstruction
    assert stages["saturated_fraction"] == 0.0
    print("PASS spinal.simulate  evoked/control ok  recon_err=%.3f uV" % stages["recon_error_uv_rms"])
