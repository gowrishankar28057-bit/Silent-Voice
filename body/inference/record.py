"""Assemble body measurements into the project observation data-contract.

See docs/data-contract.md. Measured signal features are reported with units; the
learned HARM-Net prediction is null unless a reviewed checkpoint is loaded. This
module is pure-python (numpy optional) so it is testable without a camera.
"""
from body.harmnet import FEATURE_NAMES

SCHEMA_VERSION = "1.0"
MODEL_VERSION = "harmnet-v2.0-untrained"


def feature_row(resp, motion, prox, E, M, Q):
    """Build one x_B(t) row in FEATURE_NAMES order. Missing channels -> 0 with the
    validity flag reflecting whether the respiratory estimate was available."""
    avail = getattr(resp, "status", "unavailable") == "available"
    B_hat = resp.band if avail else 0.0
    R_hat = resp.residual if avail else 0.0
    F = resp.freq_hz if avail else 0.0
    I = resp.irregularity if (avail and resp.irregularity is not None) else 0.0
    G = prox.get("proximity") or 0.0
    row = [B_hat, R_hat, motion["D"], motion["V"], motion["A"], F, E, I, G, Q,
           1.0 if avail else 0.0]
    assert len(row) == len(FEATURE_NAMES)
    return row


def observation(timestamp_utc, window_ms, resp, motion, prox, E, M, Q,
                harmnet_result=None, source="live", model_version=MODEL_VERSION):
    """Return a data-contract observation dict for the body modality."""
    measured = {
        "signed_expansion_E": round(float(E), 5),           # ROI mean divergence (1/frame)
        "magnitude_M_px": round(float(M), 4),               # mean |v_rel| (px/frame)
        "displacement_D": round(float(motion["D"]), 5),     # bounded, torso-normalized
        "velocity_V": round(float(motion["V"]), 5),
        "acceleration_A": round(float(motion["A"]), 5),
        "respiratory_hz": None if resp.status != "available" else round(resp.freq_hz, 4),
        "breaths_per_min": None if resp.status != "available" else round(resp.bpm, 1),
        "respiratory_residual": None if resp.status != "available" else round(resp.residual, 5),
        "irregularity": None if (resp.status != "available" or resp.irregularity is None)
        else round(resp.irregularity, 4),
        "hand_abdomen_proximity_G": None if prox.get("status") != "available" else (
            None if prox.get("proximity") is None else round(prox["proximity"], 4)),
        "hand_near_persistent": bool(prox.get("persistent", False)),
    }
    pred = harmnet_result or {"status": "unavailable", "prediction": None,
                              "reason": "no reviewed HARM-Net checkpoint"}
    features_available = resp.status == "available" or motion["status"] == "available"
    return {
        "schema_version": SCHEMA_VERSION,
        "modality": "body",
        "timestamp_utc": timestamp_utc,
        "window_ms": window_ms,
        "source": source,
        "provenance": "single RGB camera, abdominal ROI; monocular, non-metric depth",
        "model_version": model_version,
        "status": "available" if features_available else "unavailable",
        "features": measured if features_available else None,
        "prediction": None if pred.get("status") != "available" else {
            "target": pred.get("target"), "value": pred.get("prediction"),
            "scale": "[0,1] event score", "units": "probability-like, not pain"},
        "quality": round(float(Q), 3),
        "uncertainty": None,
        "signal_metadata": {"region": "abdomen", "units": {"flow": "px/frame"},
                            "normalization": "torso-scale"},
        "error": None if features_available else "insufficient abdominal tracking",
        "note": (pred.get("reason") if pred.get("status") != "available"
                 else ("SYNTHETIC-TRAINED model, not clinically validated"
                       if pred.get("validation") == "synthetic" else None)),
    }


if __name__ == "__main__":
    from body.respiratory import RespiratoryEstimate
    resp = RespiratoryEstimate("available", freq_hz=0.25, bpm=15.0, band=0.1,
                               residual=0.02, irregularity=0.3, n_samples=200)
    motion = {"D": 0.12, "V": 0.4, "A": 0.1, "status": "available"}
    prox = {"status": "available", "proximity": 0.8, "distance": 0.1, "persistent": True}
    row = feature_row(resp, motion, prox, E=0.05, M=1.2, Q=0.7)
    assert len(row) == len(FEATURE_NAMES)
    rec = observation("2026-12-15T04:00:00Z", 3000, resp, motion, prox, 0.05, 1.2, 0.7)
    assert rec["status"] == "available" and rec["prediction"] is None  # untrained
    assert rec["features"]["breaths_per_min"] == 15.0
    print("PASS record  bpm=%s  harmnet=%s" % (rec["features"]["breaths_per_min"], rec["note"]))
