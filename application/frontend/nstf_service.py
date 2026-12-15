"""Loopback-only NSTF service for synthetic NeuroTwin replay."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re

import torch

if __package__:
    from .nstf_model import NSTFNet
    from .spinal_replay import CHANNELS, SAMPLE_RATE, SAMPLES, SCHEMA
    from .train_nstf import CHECKPOINT_VERSION, DEFAULT_CHECKPOINT
else:
    from nstf_model import NSTFNet
    from spinal_replay import CHANNELS, SAMPLE_RATE, SAMPLES, SCHEMA
    from train_nstf import CHECKPOINT_VERSION, DEFAULT_CHECKPOINT

MAX_REQUEST_BYTES = 512 * 1024
SYNTHETIC_EVENT_CUTOFF = 0.5


def validate_packet(packet):
    if not isinstance(packet, dict):
        raise ValueError("Expected a replay packet")
    event_id = packet.get("event_id")
    if (
        packet.get("schema_version") != SCHEMA
        or packet.get("source") != "synthetic"
        or packet.get("scenario") not in ("baseline", "stimulus")
        or packet.get("signal_stage") != "simulated_calibrated"
        or packet.get("units") != "uV"
        or packet.get("sampling_rate_hz") != SAMPLE_RATE
        or packet.get("window_start_ms") != -200
        or packet.get("channels") != list(CHANNELS)
        or not isinstance(event_id, str)
        or not re.fullmatch(r"[0-9a-f]{32}", event_id)
    ):
        raise ValueError("Invalid synthetic replay metadata")
    tensor = packet.get("tensor")
    if not isinstance(tensor, list) or len(tensor) != 1:
        raise ValueError("Expected a single replay window")
    window = tensor[0]
    if not isinstance(window, list) or len(window) != len(CHANNELS):
        raise ValueError("Unexpected channel count")
    for trace in window:
        if not isinstance(trace, list) or len(trace) != SAMPLES:
            raise ValueError("Unexpected sample count")
        if not all(type(value) in (int, float) and -1000 <= value <= 1000 for value in trace):
            raise ValueError("Non-finite or out-of-range synthetic sample")
    return torch.tensor(tensor, dtype=torch.float32)


class ReplayModel:
    def __init__(self, path):
        self.model = None
        if not path.is_file():
            return
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint["model_version"] != CHECKPOINT_VERSION
            or checkpoint["schema_version"] != SCHEMA
            or checkpoint["channels"] != list(CHANNELS)
        ):
            raise ValueError("Checkpoint does not match the replay contract")
        self.mean = checkpoint["mean"]
        self.scale = checkpoint["scale"]
        if (
            self.mean.shape != (1, len(CHANNELS), 1)
            or self.scale.shape != self.mean.shape
            or not self.mean.isfinite().all()
            or not self.scale.isfinite().all()
            or not (self.scale > 0).all()
        ):
            raise ValueError("Invalid checkpoint normalization")
        self.model = NSTFNet()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def infer(self, packet):
        window = validate_packet(packet)
        result = {key: packet[key] for key in ("schema_version", "source", "event_id")}
        if self.model is None:
            return dict(result, status="unavailable", response_score=None)
        if not (window.amax(dim=2) > window.amin(dim=2)).all():
            return dict(result, status="abstained", response_score=None)
        with torch.inference_mode():
            score = float(self.model((window - self.mean) / self.scale).sigmoid().item())
        if not math.isfinite(score):
            return dict(result, status="abstained", response_score=None)
        return dict(
            result,
            status="available",
            response_score=score,
            model_version=CHECKPOINT_VERSION,
            decision_threshold=SYNTHETIC_EVENT_CUTOFF,
            event_detected=score >= SYNTHETIC_EVENT_CUTOFF,
        )


def make_handler(model):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/api/spinal/infer":
                return self.send_error(404)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError("Invalid replay payload size")
                reply = model.infer(json.loads(self.rfile.read(length)))
                status = 200
            except (ValueError, OSError) as error:
                reply = {"error": str(error)}
                status = 400
            data = json.dumps(reply, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = ReplayModel(args.checkpoint)
    with ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(model)) as server:
        status = "checkpoint loaded" if model.model is not None else "checkpoint unavailable"
        print(f"NSTF replay: http://127.0.0.1:{args.port} ({status})", flush=True)
        server.serve_forever()
