"""Serve NeuroTwin and proxy the local SilentVoice inference state."""
import argparse
import json
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHANNELS = ("face", "body", "sound")
MAX_STATE_BYTES = 256 * 1024


def read_state(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=2) as response:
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


def handler(port):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)

        def do_GET(self):
            if self.path.partition("?")[0] != "/api/state":
                return super().do_GET()
            try:
                body = read_state(port)
                status = 200
            except (OSError, ValueError, TypeError):
                body = b'{"error":"Local inference service unavailable or invalid"}'
                status = 503

            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5173)
    parser.add_argument("--backend-port", type=int, default=8000)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler(args.backend_port)) as server:
        print(f"NeuroTwin: http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()
