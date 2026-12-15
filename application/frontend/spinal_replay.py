"""Synthetic NSTF replay adapter for the optional loopback inference service."""

import json
import math
import random
import urllib.error
import urllib.request
import uuid

if __package__:
    from .virtual_model import burst
else:
    from virtual_model import burst

CHANNELS = tuple(f"SIM_ESG_{index:02d}" for index in range(1, 38))
SAMPLES = 500
SAMPLE_RATE = 1000
SCHEMA = "neurotwin.spinal.replay.v1"
MAX_REPLY_BYTES = 16 * 1024


def make_packet(scenario, event_id=None):
    """Generate a reproducible synthetic replay window from its event ID."""
    event_id = event_id or uuid.uuid4().hex
    rng = random.Random(int(event_id, 16))
    background_phase = rng.uniform(-math.pi, math.pi)
    onset = rng.uniform(229, 241)
    amplitude = rng.uniform(7, 9.4)
    width = rng.uniform(26, 34)
    period = rng.uniform(16.5, 19.5)
    burst_phase = rng.uniform(-math.pi, math.pi)
    tensor = []
    for channel in range(len(CHANNELS)):
        trace = []
        for index in range(SAMPLES):
            value = 0.9 * math.sin(index / 13 + channel / 5 + background_phase)
            value += 0.35 * math.sin(index / 3.1 + channel / 7)
            value += rng.uniform(-0.22, 0.22)
            if scenario == "stimulus":
                value += burst(index, onset + channel / 2, amplitude + channel / 8, width, period, burst_phase)
            trace.append(round(value, 5))
        tensor.append(trace)
    return {
        "schema_version": SCHEMA,
        "event_id": event_id,
        "source": "synthetic",
        "scenario": scenario,
        "signal_stage": "simulated_calibrated",
        "units": "uV",
        "sampling_rate_hz": SAMPLE_RATE,
        "window_start_ms": -200,
        "channels": list(CHANNELS),
        "tensor": [tensor],
    }


def read_model_result(reply, packet):
    if (
        not isinstance(reply, dict)
        or reply.get("schema_version") != SCHEMA
        or reply.get("event_id") != packet["event_id"]
        or reply.get("source") != packet["source"]
    ):
        raise ValueError("Spinal reply does not match the replay packet")
    status = reply.get("status")
    if status in ("unavailable", "abstained"):
        return {"status": status, "score": None}
    score = reply.get("response_score")
    if (
        status != "available"
        or not isinstance(reply.get("model_version"), str)
        or not reply["model_version"].strip()
        or type(score) not in (float, int)
        or not 0 <= score <= 1
        or not math.isfinite(score)
    ):
        raise ValueError("Spinal reply lacks a valid response score")
    result = {"status": status, "score": score, "model_version": reply["model_version"][:80]}
    if "decision_threshold" in reply or "event_detected" in reply:
        threshold = reply.get("decision_threshold")
        detected = reply.get("event_detected")
        if (
            type(threshold) not in (int, float)
            or not 0 < threshold < 1
            or type(detected) is not bool
            or detected != (score >= threshold)
        ):
            raise ValueError("Invalid synthetic event decision")
        result.update(decision_threshold=threshold, event_detected=detected)
    return result


def submit_replay(port, scenario):
    packet = make_packet(scenario)
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/spinal/infer",
        data=json.dumps(packet, allow_nan=False, separators=(",", ":")).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    result = {
        "schema_version": SCHEMA,
        "event_id": packet["event_id"],
        "source": packet["source"],
        "shape": [1, len(CHANNELS), SAMPLES],
        "sampling_rate_hz": SAMPLE_RATE,
        "units": packet["units"],
        "status": "unavailable",
        "score": None,
    }
    # Use the actual center channel from the packet passed to NSTF.
    channel_index = len(CHANNELS) // 2
    result["trace"] = {
        "channel": packet["channels"][channel_index],
        "samples": packet["tensor"][0][channel_index],
        "window_start_ms": packet["window_start_ms"],
    }
    try:
        with urllib.request.urlopen(request, timeout=1.5) as response:
            raw = response.read(MAX_REPLY_BYTES + 1)
        if len(raw) > MAX_REPLY_BYTES:
            raise ValueError("Spinal reply exceeds the size limit")
        result.update(read_model_result(json.loads(raw), packet))
    except urllib.error.HTTPError as error:
        error.close()
        result["reason"] = (
            "endpoint_unavailable" if error.code in (404, 501, 503) else "backend_rejected"
        )
    except OSError:
        result["reason"] = "service_unavailable"
    except (ValueError, OverflowError):
        result["reason"] = "invalid_reply"
    return result
