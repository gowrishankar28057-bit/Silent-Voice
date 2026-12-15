"""Combine aligned per-modality records into one multimodal observation.

Independent evidence streams with a shared clock. The combined 'prediction' is a
trained-fusion score only when FusionInference returns one; otherwise it is null
and fusion_status says why. Pure-python; testable without devices.
"""
import time

SCHEMA_VERSION = "1.0"


PROVENANCE = {
    "live": "one camera (face+abdomen), one microphone; common monotonic clock",
    "replay": "recorded/simulated replay (incl. NeuroTwin spinal); segregated from live",
}


def combine(aligned, fusion_result=None, subject="session-local",
            timestamp_utc=None, session_kind="live"):
    timestamp_utc = timestamp_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    modalities = {}
    any_fresh_available = False
    for m, info in aligned.items():
        rec = info.get("record")
        status = rec["status"] if rec else "unavailable"
        fresh = bool(rec) and not info.get("stale", True)
        if fresh and status == "available":
            any_fresh_available = True
        modalities[m] = {
            "status": status,
            "fresh": fresh,
            "stale": info.get("stale", True),
            "age_s": info.get("age_s"),
            "source": (rec.get("source") if rec else None),
            "quality": (rec.get("quality") if rec else None),
            "prediction": (rec.get("prediction") if rec else None),
        }
    fusion = fusion_result or {
        "status": "unavailable", "prediction": None, "weights": None,
        "reason": "trained fusion unavailable (no synchronized paired labels)"}
    return {
        "schema_version": SCHEMA_VERSION,
        "modality": "multimodal",
        "timestamp_utc": timestamp_utc,
        "subject": subject,
        "session_kind": session_kind,          # live | replay (never mixed)
        "status": "available" if any_fresh_available else "unavailable",
        "modalities": modalities,
        "fusion_status": fusion["status"],
        "prediction": fusion.get("prediction") if fusion["status"] == "available" else None,
        "fusion_weights": fusion.get("weights"),
        "note": (fusion.get("reason") if fusion["status"] != "available"
                 else ("SYNTHETIC-TRAINED fusion, not clinically validated"
                       if fusion.get("validation") == "synthetic" else None)),
        "provenance": PROVENANCE.get(session_kind, PROVENANCE["live"]),
    }


if __name__ == "__main__":
    aligned = {
        "face": {"record": {"status": "available", "quality": 0.8, "prediction": None}, "age_s": 0.05, "stale": False},
        "body": {"record": {"status": "available", "quality": 0.7, "prediction": None}, "age_s": 0.08, "stale": False},
        "sound": {"record": {"status": "available", "quality": 0.5, "prediction": None}, "age_s": 0.9, "stale": True},
    }
    rec = combine(aligned)
    assert rec["status"] == "available"
    assert rec["modalities"]["sound"]["fresh"] is False
    assert rec["prediction"] is None and rec["fusion_status"] == "unavailable"
    empty = combine({m: {"record": None, "age_s": None, "stale": True} for m in ("face", "body", "sound")})
    assert empty["status"] == "unavailable"
    print("PASS aggregator  note=%s" % rec["note"])
