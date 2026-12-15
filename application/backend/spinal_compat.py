"""Compatibility bridge: Sarvesh's frontend replay packet <-> my spinal_infer.

Non-destructive Option C step 1. Lets `application/frontend/` (serve.py ->
spinal_replay.submit_replay) POST its `neurotwin.spinal.replay.v1` packet to MY
backend's `/api/spinal/infer` and get back the response shape its `neurotwin.js` /
`read_model_result` already expects -- so his frontend can point `--spinal-port` at
my backend with no change to his code. None of his files are modified or retired.

The packet is validated exactly as his `nstf_service.validate_packet` does, then
mapped to my `spinal_infer` (which runs the shared NSTF model with full tensor/
provenance validation and honest gating). The record is mapped back to his
`{status, response_score, event_detected}` reply. Invalid packets raise ValueError
(the route returns HTTP 400, matching his service).
"""
import re
import numpy as np

from spinal.inference.adapter import spinal_infer, ChannelSchema

HIS_SCHEMA = "neurotwin.spinal.replay.v1"
HIS_CHANNELS = tuple(f"SIM_ESG_{i:02d}" for i in range(1, 38))
HIS_SAMPLES = 500
HIS_FS = 1000
CUTOFF = 0.5
_EVENT_RE = re.compile(r"[0-9a-f]{32}")


def his_channel_schema():
    return ChannelSchema(list(HIS_CHANNELS), [True] * len(HIS_CHANNELS), version=HIS_SCHEMA)


def is_replay_packet(body):
    return isinstance(body, dict) and body.get("schema_version") == HIS_SCHEMA


def validate_and_extract(packet):
    """Replicate his strict packet validation; return z [37, 500] float array."""
    event_id = packet.get("event_id")
    if (packet.get("schema_version") != HIS_SCHEMA
            or packet.get("source") != "synthetic"
            or packet.get("scenario") not in ("baseline", "stimulus")
            or packet.get("signal_stage") != "simulated_calibrated"
            or packet.get("units") != "uV"
            or packet.get("sampling_rate_hz") != HIS_FS
            or packet.get("window_start_ms") != -200
            or packet.get("channels") != list(HIS_CHANNELS)
            or not isinstance(event_id, str)
            or not _EVENT_RE.fullmatch(event_id)):
        raise ValueError("Invalid synthetic replay metadata")
    tensor = packet.get("tensor")
    if not isinstance(tensor, list) or len(tensor) != 1:
        raise ValueError("Expected a single replay window")
    window = tensor[0]
    if not isinstance(window, list) or len(window) != len(HIS_CHANNELS):
        raise ValueError("Unexpected channel count")
    for trace in window:
        if not isinstance(trace, list) or len(trace) != HIS_SAMPLES:
            raise ValueError("Unexpected sample count")
        if not all(type(v) in (int, float) and -1000 <= v <= 1000 for v in trace):
            raise ValueError("Non-finite or out-of-range synthetic sample")
    return np.asarray(window, dtype=np.float64)


def infer_packet(packet, checkpoint=None, standardizer=None):
    """Validate his packet, run my spinal_infer, map to his reply shape.
    Raises ValueError on an invalid packet (caller returns HTTP 400)."""
    z = validate_and_extract(packet)
    meta = {
        "source": "simulated",                     # his 'synthetic' -> my 'simulated'
        "channel_order": list(HIS_CHANNELS),
        "fs": HIS_FS, "units": "microvolt",
        "region_label": "schematic (replay packet; not localized)",
        "provenance": "NeuroTwin frontend replay packet (synthetic)",
    }
    rec = spinal_infer(z, meta, checkpoint=checkpoint,
                       schema=his_channel_schema(), standardizer=standardizer)
    base = {"schema_version": HIS_SCHEMA, "event_id": packet["event_id"],
            "source": packet["source"]}
    if rec["status"] == "error":
        raise ValueError(rec.get("error") or "invalid replay window")
    if rec["status"] != "available" or not rec.get("prediction"):
        return dict(base, status="unavailable", response_score=None)
    score = float(rec["prediction"]["value"])
    return dict(base, status="available", response_score=score,
                model_version=rec.get("model_version", "nstfnet-v1-candidate"),
                decision_threshold=CUTOFF, event_detected=score >= CUTOFF)


if __name__ == "__main__":
    import uuid, math, torch
    from spinal.models.nstfnet import NSTFNet

    def make_packet(scenario):
        tensor = []
        for ch in range(len(HIS_CHANNELS)):
            trace = []
            for i in range(HIS_SAMPLES):
                v = 0.9 * math.sin(i / 13 + ch / 5) + 0.35 * math.sin(i / 3.1 + ch / 7)
                if scenario == "stimulus":
                    off = i - (235 + ch / 2)
                    v += 18 * math.exp(-(off / 30) ** 2) * math.sin(2 * math.pi * off / 8)
                trace.append(round(v, 5))
            tensor.append(trace)
        return {"schema_version": HIS_SCHEMA, "event_id": uuid.uuid4().hex,
                "source": "synthetic", "scenario": scenario,
                "signal_stage": "simulated_calibrated", "units": "uV",
                "sampling_rate_hz": HIS_FS, "window_start_ms": -200,
                "channels": list(HIS_CHANNELS), "tensor": [tensor]}

    pkt = make_packet("stimulus")
    assert is_replay_packet(pkt) and not is_replay_packet({"z": []})
    # no checkpoint -> his 'unavailable' shape (not an error)
    r0 = infer_packet(pkt)
    assert r0["status"] == "unavailable" and r0["response_score"] is None
    assert r0["event_id"] == pkt["event_id"] and r0["schema_version"] == HIS_SCHEMA
    # reviewed checkpoint -> 'available' with a score + event decision
    net = NSTFNet()
    ck = {"state_dict": net.state_dict(), "n_channels": 37, "hidden": 32,
          "reviewed": True, "validation": "synthetic"}
    r1 = infer_packet(pkt, checkpoint=ck, standardizer=(np.zeros(37), np.ones(37) * 3))
    assert r1["status"] == "available" and 0.0 <= r1["response_score"] <= 1.0
    assert r1["event_detected"] == (r1["response_score"] >= CUTOFF)
    # bad packet -> ValueError (route would return 400)
    bad = dict(pkt); bad["units"] = "mV"
    try:
        infer_packet(bad); raise AssertionError("should reject")
    except ValueError:
        pass
    print("PASS spinal_compat  packet<->spinal_infer bridge (unavailable/available/reject)")
