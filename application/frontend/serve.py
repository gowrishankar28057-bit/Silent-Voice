"""Local-only frontend server and read-only bridge to SilentVoice /state."""
import argparse
import json
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def handler(port):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(ROOT), **kwargs)
        def do_GET(self):
            if self.path != "/api/state":
                return super().do_GET()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/state", timeout=2) as res:
                    data = json.loads(res.read(262144))
                if not isinstance(data, dict) or data.get("modality") != "multimodal":
                    raise ValueError("Unexpected state schema")
                body = json.dumps(data, allow_nan=False).encode()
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
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=5173)
    p.add_argument("--backend-port", type=int, default=8000)
    a = p.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", a.port), handler(a.backend_port)) as server:
        print(f"NeuroTwin: http://127.0.0.1:{a.port}", flush=True)
        server.serve_forever()
