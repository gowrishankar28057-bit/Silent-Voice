"""Spinal observation record (data-contract compliant, pure-python).

Mirrors face/body/sound records. A spinal record carries signal_metadata (sample
rate, channels, units, region label) and keeps source provenance explicit:
'recorded' (authorized replay), 'simulated' (NeuroTwin fixture) or 'live'. A
learned prediction is included ONLY when NSTFNetInference returns one; otherwise
null with a reason. Synthetic-trained predictions are labelled as such and are
never clinical validation.
"""
import time

SCHEMA_VERSION = "1.0"


def build_record(source, status, signal_metadata, features=None, prediction=None,
                 quality=None, uncertainty=None, model_version="nstfnet-v1-candidate",
                 provenance="", error=None, window_ms=500, timestamp_utc=None,
                 validation=None, embedding=None):
    note = None
    if prediction is not None and validation == "synthetic":
        note = "SYNTHETIC-TRAINED response-class score, not clinically validated"
    return {
        "schema_version": SCHEMA_VERSION,
        "modality": "spinal",
        "timestamp_utc": timestamp_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "window_ms": window_ms,
        "source": source,                       # live | recorded | simulated
        "provenance": provenance,
        "model_version": model_version,
        "status": status,                       # available | unavailable | error
        "features": features,
        "prediction": prediction,               # typed {target,scale,value} or null
        "quality": quality,                     # input quality, not pain confidence
        "uncertainty": uncertainty,             # only if validated, else null
        "signal_metadata": signal_metadata,
        "embedding": embedding,                 # only when a valid model produced it
        "error": error,
        "note": note,
    }


if __name__ == "__main__":
    sm = {"fs": 1000, "channels": 37, "units": "microvolt",
          "region_label": "schematic-C7 (not localized)"}
    r = build_record("simulated", "unavailable", sm,
                     provenance="NeuroTwin virtual hardware; no patient")
    assert r["modality"] == "spinal" and r["prediction"] is None
    assert r["uncertainty"] is None and r["note"] is None
    r2 = build_record("simulated", "available", sm,
                      prediction={"target": "experimental_response_class",
                                  "scale": "probability[0,1]", "value": 0.7},
                      validation="synthetic")
    assert "SYNTHETIC-TRAINED" in r2["note"]
    print("PASS spinal.record  source=%s status=%s" % (r["source"], r["status"]))
