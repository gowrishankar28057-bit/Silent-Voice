"""SilentVoice local test application launcher (stdlib HTTP; no Flask).

  python -P -B -m application.backend.run --host 127.0.0.1 --port 8000
  python -P -B -m application.backend.run --self-test     # headless end-to-end check

Serves two SEPARATE modes on loopback:
  /live    A. live camera+mic check (face/body/sound; device test pending on this host)
  /replay  B. NeuroTwin spinal replay (virtual hammer -> ADC -> NSTF-Net -> demo monitor)

HTTP API:
  GET  /api/replay/step?condition=&source=&corrupt=   run one virtual-hammer step
  GET  /api/monitor/state                             health-monitor state
  GET  /api/alerts/latest                             latest alert (or null)
  POST /api/alerts/acknowledge  {alert_id}            acknowledge an alert
  POST /api/spinal/infer        {z:[[..]], meta:{..}} raw spinal inference
  GET  /api/live/start?device=  /api/live/stop  /api/live/state

Normal = no active alert (not pain-free). The camera/microphone are never exposed
to the network. ElevenLabs TTS is off by default (local fallback).
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

from application.backend.replay import SpinalReplay
from application.backend.monitor import HealthMonitor, live_monitor_state
from application.backend import ui
from application.backend.spinal_compat import is_replay_packet, infer_packet
from spinal.inference.adapter import spinal_infer, ChannelSchema, MAX_SAMPLES

MAX_BODY = 8 * 1024 * 1024          # 8 MB payload bound


class AppState:
    def __init__(self, enable_tts=False, use_checkpoint=True):
        self.replay = SpinalReplay(use_checkpoint=use_checkpoint)
        from application.backend.voice import VoiceNotifier, VoiceConfig
        from application.backend.alerts import AlertEngine
        cfg = VoiceConfig.from_env()               # ELEVENLABS_* env vars
        if enable_tts:
            cfg.enabled = True
        self.monitor = HealthMonitor(AlertEngine(), VoiceNotifier(config=cfg))
        self.schema = ChannelSchema.default_37()
        self.live = None            # lazily created IntegratedProvider
        self.lock = threading.Lock()

    def replay_step(self, condition, source, corrupt):
        with self.lock:
            step = self.replay.step(condition=condition, source=source, corrupt=corrupt)
            step["monitor"] = self.monitor.ingest_replay(step)
            return step

    def live_state(self):
        if self.live is None:
            from multimodal.aggregator import combine
            from multimodal.clock import MODALITIES
            empty = {m: {"record": None, "age_s": None, "stale": True} for m in MODALITIES}
            s = combine(empty)
            s["note"] = "live provider not started on this host (device test pending)"
            return s
        return self.live()

    def live_start(self, device):
        try:
            from multimodal.server import IntegratedProvider
            if self.live is None:
                self.live = IntegratedProvider(device=int(device))
                self.live.start()
            return {"ok": True, "message": f"live provider started on device {device}"}
        except Exception as e:
            return {"ok": False,
                    "message": f"could not start devices here ({type(e).__name__}); "
                               f"run on real hardware. Device test pending."}

    def live_stop(self):
        if self.live is not None:
            self.live.stop()
            self.live = None
        return {"ok": True}


def make_handler(state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype="application/json", code=200):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            elif isinstance(body, str):
                body = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self):
            n = int(self.headers.get("Content-Length", 0))
            if n <= 0 or n > MAX_BODY:
                return None, "missing or oversized body"
            try:
                return json.loads(self.rfile.read(n).decode()), None
            except Exception:
                return None, "invalid JSON"

        def do_GET(self):
            u = urlparse(self.path)
            p, q = u.path, parse_qs(u.query)
            if p == "/":
                return self._send(ui.INDEX, "text/html; charset=utf-8")
            if p == "/live":
                return self._send(ui.LIVE, "text/html; charset=utf-8")
            if p == "/replay":
                return self._send(ui.REPLAY, "text/html; charset=utf-8")
            if p == "/api/replay/step":
                return self._send(state.replay_step(
                    q.get("condition", ["evoked"])[0], q.get("source", ["simulated"])[0],
                    q.get("corrupt", ["0"])[0] in ("1", "true", "True")))
            if p == "/api/monitor/state":
                return self._send(state.monitor.state())
            if p == "/api/alerts/latest":
                return self._send(state.monitor.alerts.latest() or {"active": None})
            if p == "/api/live/state":
                return self._send(state.live_state())
            if p == "/api/live/start":
                return self._send(state.live_start(q.get("device", ["0"])[0]))
            if p == "/api/live/stop":
                return self._send(state.live_stop())
            return self._send({"error": "not found"}, code=404)

        def do_POST(self):
            u = urlparse(self.path)
            if u.path == "/api/alerts/acknowledge":
                data, err = self._read_json()
                if err:
                    return self._send({"error": err}, code=400)
                ok = state.monitor.alerts.acknowledge(data.get("alert_id", ""))
                return self._send({"ok": ok})
            if u.path == "/api/spinal/infer":
                data, err = self._read_json()
                if err:
                    return self._send({"error": err}, code=400)
                # Compat: accept Sarvesh's frontend replay packet unchanged.
                if is_replay_packet(data):
                    try:
                        reply = infer_packet(data, checkpoint=state.replay.checkpoint,
                                             standardizer=state.replay.standardizer)
                    except ValueError as e:
                        return self._send({"error": str(e)}, code=400)
                    return self._send(reply)
                z = data.get("z")
                meta = data.get("meta", {})
                if z is None:
                    return self._send({"error": "missing tensor 'z'"}, code=400)
                arr = np.asarray(z, dtype=np.float64)
                if arr.ndim == 2 and arr.shape[1] > MAX_SAMPLES:
                    return self._send({"error": "window too long"}, code=400)
                rec = spinal_infer(arr, meta, schema=state.schema)
                return self._send(rec)
            return self._send({"error": "not found"}, code=404)
    return H


class App:
    def __init__(self, state, host="127.0.0.1", port=8000):
        self.httpd = ThreadingHTTPServer((host, port), make_handler(state))

    @property
    def url(self):
        a = self.httpd.server_address
        return f"http://{a[0]}:{a[1]}/"

    def start_background(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def serve_forever(self):
        self.httpd.serve_forever()

    def stop(self):
        self.httpd.shutdown()


def self_test():
    import urllib.request
    state = AppState(enable_tts=False, use_checkpoint=True)
    app = App(state, port=0)
    app.start_background()
    base = app.url

    def get(path):
        return json.loads(urllib.request.urlopen(base + path, timeout=5).read())

    def post(path, obj):
        req = urllib.request.Request(base + path, data=json.dumps(obj).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=5).read())

    assert b"NEUROTWIN" in urllib.request.urlopen(base, timeout=5).read()
    # replay: control stays normal
    s = get("api/replay/step?condition=control")
    assert s["monitor"]["status"] == "normal" and s["record"]["status"] in ("unavailable", "available")
    # three evoked windows -> simulation alert + voice fallback
    for _ in range(3):
        s = get("api/replay/step?condition=evoked")
    assert s["monitor"]["status"] == "alert", s["monitor"]["status"]
    alert = s["monitor"]["active_alert"]
    assert alert["kind"] == "simulation-alert" and s["monitor"]["voice"]["mode"] == "local-fallback"
    # tensor propagation visible in ADC stages / waveform
    assert s["adc_stages"]["saturated_fraction"] == 0.0 and s["waveform"]["raw_uv"]
    # acknowledge -> back to normal
    assert post("api/alerts/acknowledge", {"alert_id": alert["alert_id"]})["ok"]
    assert get("api/monitor/state")["status"] == "normal"
    # corrupted input -> record error, no alert
    sc = get("api/replay/step?condition=evoked&corrupt=1")
    assert sc["record"]["status"] == "error"
    # raw spinal infer API: valid (unavailable w/o ckpt here) + bad dims rejected
    from spinal.signal_processing.simulate import simulate_window
    ev, meta = simulate_window("evoked", seed=5)
    meta2 = {"source": "simulated", "channel_order": state.schema.names, "fs": 1000}
    r = post("api/spinal/infer", {"z": ev.tolist(), "meta": meta2})
    assert r["modality"] == "spinal" and r["status"] in ("unavailable", "available")
    rbad = post("api/spinal/infer", {"z": ev[:5].tolist(), "meta": meta2})
    assert rbad["status"] == "error"
    # live state unavailable headless
    ls = get("api/live/state")
    assert ls["status"] == "unavailable"
    app.stop()
    print("PASS application.run self-test  alert=%s voice=%s model=%s"
          % (alert["alert_id"], s["monitor"]["voice"]["mode"], state.replay.model_state()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--enable-tts", action="store_true",
                    help="allow server-side ElevenLabs TTS (needs ELEVENLABS_API_KEY; "
                         "transmits a generic line off-device -- operator consent)")
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="ignore the local synthetic NSTF-Net checkpoint")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    state = AppState(enable_tts=args.enable_tts, use_checkpoint=not args.no_checkpoint)
    app = App(state, host=args.host, port=args.port)
    print("SilentVoice app at", app.url, "(modes: /live and /replay; Ctrl-C to stop)")
    print("  NSTF-Net:", state.replay.model_state())
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        app.stop()


if __name__ == "__main__":
    main()
