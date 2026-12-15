"""Assemble sound measurements into the project observation data-contract.

Measured acoustic descriptors are reported with units; RAST-Net event scores are
null unless a reviewed checkpoint is loaded. Source attribution defaults to
unknown. Pure-python; testable without a microphone.
"""
SCHEMA_VERSION = "1.0"
MODEL_VERSION = "rastnet-v1-untrained"


def observation(timestamp_utc, window_ms, descr, quality, rast_result=None,
                source="live", model_version=MODEL_VERSION):
    measured = {
        "rms": round(float(descr["rms"]), 5),
        "spectral_centroid_hz": round(float(descr["centroid"]), 1),
        "f0_hz": None if descr["f0"] <= 0 else round(float(descr["f0"]), 1),
        "hnr_db": round(float(descr["hnr"]), 2),
        "voiced_fraction": round(float(descr["duration"]), 3),
        "onset_recurrence": int(descr["recurrence"]),
    }
    rast = rast_result or {"status": "unavailable", "scores": None,
                           "attribution": "unknown",
                           "reason": "no reviewed RAST-Net checkpoint"}
    return {
        "schema_version": SCHEMA_VERSION,
        "modality": "sound",
        "timestamp_utc": timestamp_utc,
        "window_ms": window_ms,
        "source": source,
        "provenance": "single microphone, 16 kHz mono; custom Log-Mel front end",
        "model_version": model_version,
        "status": "available",
        "features": measured,
        "prediction": None if rast.get("status") != "available" else {
            "target": "acoustic_events", "scores": rast.get("scores"),
            "scale": "[0,1] per event", "units": "probability-like, not pain"},
        "attribution": rast.get("attribution", "unknown"),
        "quality": round(float(quality), 3),
        "uncertainty": None,
        "signal_metadata": {"sample_rate": 16000, "channels": 1,
                            "units": {"amplitude": "normalized [-1,1]"}},
        "error": None,
        "note": (rast.get("reason") if rast.get("status") != "available"
                 else ("SYNTHETIC-TRAINED model, not clinically validated"
                       if rast.get("validation") == "synthetic" else None)),
    }


if __name__ == "__main__":
    d = {"rms": 0.1, "centroid": 320.0, "f0": 200.0, "hnr": 6.0, "duration": 0.4, "recurrence": 2}
    rec = observation("2026-12-15T04:00:00Z", 2000, d, 0.7)
    assert rec["modality"] == "sound" and rec["status"] == "available"
    assert rec["prediction"] is None and rec["attribution"] == "unknown"
    assert rec["features"]["f0_hz"] == 200.0
    print("PASS sound.record  note=%s" % rec["note"])
