"""Serve NeuroTwin, its synthetic signal simulator, and the local inference bridge."""
import argparse
from http.client import HTTPException
import json
import math
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__:
    from .spinal_replay import submit_replay
    from .virtual_model import WINDOW_SIZE, amplify, burst, load_model, predict
else:
    from spinal_replay import submit_replay
    from virtual_model import WINDOW_SIZE, amplify, burst, load_model, predict

ROOT = Path(__file__).resolve().parent
CHANNELS = ("face", "body", "sound")
MAX_STATE_BYTES = 256 * 1024
LOOPBACK_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def read_state(port):
    with LOOPBACK_HTTP.open(f"http://127.0.0.1:{port}/state", timeout=2) as response:
        raw = response.read(MAX_STATE_BYTES + 1)

    if len(raw) > MAX_STATE_BYTES:
        raise ValueError("State response exceeds the size limit")
    state = json.loads(raw)
    if (
        not isinstance(state, dict)
        or state.get("modality") != "multimodal"
        or not isinstance(state.get("timestamp_utc"), str)
        or not state["timestamp_utc"]
        or not isinstance(state.get("fusion_status"), str)
        or not isinstance(state.get("modalities"), dict)
        or not all(isinstance(state["modalities"].get(channel), dict) for channel in CHANNELS)
    ):
        raise ValueError("Unexpected state schema")
    return json.dumps(state, allow_nan=False).encode()


def simulate_signal(scenario):
    """Process a deterministic test waveform in arbitrary units."""
    gain = 4
    raw = []
    for index in range(WINDOW_SIZE):
        sample = 0.025 * math.sin(index / 2) + 0.015 * math.sin(index)
        if scenario == "stimulus":
            sample += burst(index, center=32, amplitude=0.24, width=7, period=8)
        raw.append(sample)
    amplified = amplify(raw, gain)
    model = load_model()
    score = predict(amplified, model)
    cutoff = model["cutoff"]
    return {
        "source": "synthetic",
        "scenario": scenario,
        "input": [round(value, 4) for value in raw],
        "amplified": [round(value, 4) for value in amplified],
        "gain": gain,
        "peak": round(max(map(abs, amplified)), 4),
        "model": model["id"],
        "score": score,
        "cutoff": cutoff,
        "event_detected": score >= cutoff,
    }


def handler(port, spinal_port=None, live_source="external"):
    replay_port = port if spinal_port is None else spinal_port
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def do_GET(self):
            if self.path.partition("?")[0] != "/api/state":
                return super().do_GET()
            try:
                body = read_state(port)
            except (OSError, HTTPException):
                error = f"Live multimodal service is unavailable at 127.0.0.1:{port}."
            except (ValueError, TypeError):
                error = f"Live multimodal service at 127.0.0.1:{port} returned invalid state."
            else:
                return self.send_json(200, body, live_source=live_source)
            self.send_json(503, json.dumps({"error": error}).encode())

        def do_POST(self):
            if self.path not in ("/api/virtual-signal", "/api/spinal/replay"):
                return self.send_error(404)
            if self.headers.get_content_type() != "application/json":
                return self.send_json(415, b'{"error":"Expected application/json"}')
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 256:
                    raise ValueError("Invalid request length")
                data = json.loads(self.rfile.read(length))
                if not isinstance(data, dict) or data.get("scenario") not in ("baseline", "stimulus"):
                    raise ValueError("Unknown simulation scenario")
            except (ValueError, OSError):
                return self.send_json(400, b'{"error":"Expected baseline or stimulus scenario"}')
            if self.path == "/api/spinal/replay":
                return self.send_json(200, json.dumps(submit_replay(replay_port, data["scenario"])).encode())
            try:
                result = simulate_signal(data["scenario"])
            except (OSError, ValueError, KeyError):
                return self.send_json(503, b'{"error":"Virtual model unavailable"}')
            self.send_json(200, json.dumps(result, allow_nan=False).encode())

        def send_json(self, status, body, live_source=None):
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                if live_source:
                    self.send_header("X-NeuroTwin-Live-Source", live_source)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                # Reloading or leaving a stage can cancel a browser request mid-response.
                self.close_connection = True

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5173)
    parser.add_argument("--backend-port", type=int, default=8000)
    parser.add_argument("--spinal-port", type=int, help="Optional standalone NSTF replay service port")
    parser.add_argument("--live-source", choices=("external", "preview", "devices"), default="external")
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.backend_port, args.spinal_port, args.live_source)) as server:
        print(f"NeuroTwin: http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
