"""NeuroTwin adapter + spinal inference core (the body of POST /api/spinal/infer).

Accepts an actual signal tensor + metadata, validates it hard, runs the
deterministic front end (SSP optional, S4 standardize with checkpoint-stored
mu/sigma, S5 band features), and calls NSTFNetInference. Returns a spinal record.

Validation rejects: wrong dimensionality, channel-count / ordering mismatch
against the versioned schema, NaN / inf, ADC saturation, and missing provenance.
It NEVER relabels a simulated window as measured, and NEVER replays a different
stimulus as if it were the requested one. A learned score requires a reviewed
checkpoint; otherwise the record is 'unavailable' with the measured features and
quality still reported.
"""
import numpy as np

from spinal.signal_processing.preprocess import (apply_ssp, ssp_projector,
                                                 standardize, quality_gate)
from spinal.mathematics.spectral import band_feature_matrix
from spinal.models.nstfnet import NSTFNetInference, N_CHANNELS
from spinal.inference.record import build_record

VALID_SOURCES = ("live", "recorded", "simulated")
MAX_SAMPLES = 20000          # payload bound: reject absurd windows
DEFAULT_BANDS = ((0, 30), (30, 150), (150, 350))


class ChannelSchema:
    """Versioned explicit channel mapping/mask. ESG channels are the signal;
    ECG/EMG are auxiliary artifact sources, not arbitrary first-N channels."""

    def __init__(self, names, esg_mask, version="v1"):
        if len(names) != len(esg_mask):
            raise ValueError("names and esg_mask length mismatch")
        self.names = list(names)
        self.esg_mask = [bool(x) for x in esg_mask]
        self.version = version

    @property
    def n_channels(self):
        return len(self.names)

    @classmethod
    def default_37(cls):
        names = [f"ESG{i:02d}" for i in range(37)]
        mask = [True] * 37
        return cls(names, mask, version="v1-synthetic37")


def _validate(z, meta, schema):
    errors = []
    if not isinstance(meta, dict) or not meta.get("source"):
        errors.append("missing provenance/source")
    elif meta.get("source") not in VALID_SOURCES:
        errors.append(f"invalid source {meta.get('source')!r}")
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        errors.append(f"tensor must be 2-D [C,T], got shape {z.shape}")
        return z, errors
    c, t = z.shape
    if c != schema.n_channels:
        errors.append(f"channel count {c} != schema {schema.n_channels}")
    if t < 2 or t > MAX_SAMPLES:
        errors.append(f"time length {t} out of bounds [2,{MAX_SAMPLES}]")
    if not np.isfinite(z).all():
        errors.append("non-finite samples (NaN/inf)")
    declared = meta.get("channel_order")
    if declared is not None and list(declared) != schema.names:
        errors.append("channel order does not match versioned schema")
    if meta.get("saturated_fraction", 0.0) > 0.0:
        errors.append("ADC saturation present in window")
    return z, errors


def spinal_infer(z, meta, checkpoint=None, schema=None, ssp_basis=None,
                 standardizer=None, bands=DEFAULT_BANDS):
    """Core of /api/spinal/infer. `standardizer` = (mu, sigma) from the checkpoint
    (train fit); without it the model input cannot be honestly standardized, so a
    learned score stays unavailable. Returns a spinal observation record."""
    schema = schema or ChannelSchema.default_37()
    z, errors = _validate(z, meta, schema)
    fs = float(meta.get("fs", 1000.0)) if isinstance(meta, dict) else 1000.0
    sm = {"fs": fs, "channels": schema.n_channels, "units": meta.get("units", "microvolt")
          if isinstance(meta, dict) else "microvolt",
          "schema_version": schema.version,
          "region_label": (meta.get("region_label") if isinstance(meta, dict) else None)}
    source = meta.get("source", "unknown") if isinstance(meta, dict) else "unknown"
    provenance = meta.get("provenance", "") if isinstance(meta, dict) else ""
    if errors:
        return build_record(source if source in VALID_SOURCES else "unknown", "error",
                            sm, provenance=provenance,
                            error="; ".join(errors), window_ms=int(1000 * z.shape[-1] / fs)
                            if z.ndim == 2 else None)

    # S3 optional SSP artifact projection
    x = z
    if ssp_basis is not None:
        x = apply_ssp(x, ssp_projector(ssp_basis))
    # quality gate (input quality, not pain confidence)
    g = quality_gate(x, expected_channels=schema.n_channels,
                     artifact_ratio=float(meta.get("artifact_ratio", 0.0)))
    # S5 auxiliary band features (always reportable)
    feats = band_feature_matrix(x, fs, list(bands))
    features = {"band_power_mean": [round(float(v), 4) for v in feats.mean(0)],
                "bands_hz": [list(b) for b in bands]}

    # S4 standardize for the model (train-fit mu/sigma only)
    pred, validation, embedding, status = None, None, None, "unavailable"
    inf = NSTFNetInference(checkpoint)
    if inf.available and standardizer is not None:
        mu, sigma = standardizer
        zc = standardize(x, mu, sigma)
        out = inf.predict(zc, source=source)
        status = out["status"]
        if out["status"] == "available":
            pred = out["prediction"]
            validation = out.get("validation")
    else:
        # honest reason even when quality is fine
        status = "unavailable"

    return build_record(
        source, status if (inf.available and standardizer is not None) else "unavailable",
        sm, features=features, prediction=pred,
        quality=g["quality"], provenance=provenance,
        window_ms=int(1000 * z.shape[-1] / fs), validation=validation,
        embedding=embedding,
        error=None)


if __name__ == "__main__":
    from spinal.signal_processing.simulate import simulate_window, amplifier_adc_roundtrip
    from spinal.models.nstfnet import NSTFNet
    import torch

    schema = ChannelSchema.default_37()
    ev, meta = simulate_window("evoked", seed=2)
    meta["channel_order"] = schema.names

    # untrained -> unavailable but features + quality present
    rec = spinal_infer(ev, meta, schema=schema)
    assert rec["status"] == "unavailable" and rec["prediction"] is None
    assert rec["features"]["band_power_mean"] and rec["quality"] is not None

    # bad tensors are rejected with error status
    bad = ev.copy(); bad[0, 0] = np.nan
    assert spinal_infer(bad, meta, schema=schema)["status"] == "error"
    assert spinal_infer(ev[:10], meta, schema=schema)["status"] == "error"   # channel count
    assert spinal_infer(ev, {"source": "simulated", "saturated_fraction": 0.1},
                        schema=schema)["status"] == "error"
    assert spinal_infer(ev, {}, schema=schema)["status"] == "error"          # no provenance

    # reviewed checkpoint + standardizer -> available (synthetic-labelled)
    net = NSTFNet()
    ck = {"state_dict": net.state_dict(), "n_channels": 37, "hidden": 32,
          "reviewed": True, "validation": "synthetic"}
    mu = np.zeros(37); sigma = np.ones(37) * 3.0
    rec2 = spinal_infer(ev, meta, checkpoint=ck, schema=schema, standardizer=(mu, sigma))
    assert rec2["status"] == "available" and rec2["prediction"]["scale"].startswith("prob")
    assert "SYNTHETIC-TRAINED" in rec2["note"]
    print("PASS spinal.adapter  untrained=unavailable, bad=error, reviewed=available")
