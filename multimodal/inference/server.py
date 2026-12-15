"""Local loopback integrated preview (Python stdlib HTTP server, no Flask).

Serves a dashboard at 127.0.0.1 that polls /state and shows Face, Body and Sound
panels with status, quality, provenance and fusion status. Trained fusion is
unavailable (no synchronized paired labels), so the combined score reads
'unavailable' -- the page presents measured vs model vs unavailable honestly.
Loopback only; the camera/microphone are never exposed to the network. Use:
  python -P -B -m multimodal.server               # integrated live preview (camera+mic)
  python -P -B -m multimodal.server --demo         # serve a static 'all unavailable' record
  python -P -B -m multimodal.server --self-test    # headless server check, no devices
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from multimodal.synchronization.clock import Synchronizer, MODALITIES
from multimodal.aggregator import combine
from multimodal.fusion import FusionInference

PAGE = """<!doctype html><html><head><meta charset=utf-8><title>SilentVoice Preview</title>
<style>body{background:#0c1821;color:#edf5f7;font-family:system-ui;margin:0;padding:24px}
h1{font-size:20px;color:#61e4c2}.row{display:flex;gap:16px;flex-wrap:wrap}
.card{background:#142932;border-radius:12px;padding:16px;min-width:220px}
.k{color:#aac2cc;font-size:13px}.v{font-size:16px}.u{color:#f0a3a3}.a{color:#61e4c2}
small{color:#aac2cc}</style></head><body>
<h1>SilentVoice &mdash; integrated preview (research)</h1>
<div id=app class=row></div>
<p><small id=note></small></p>
<script>
async function tick(){let r=await fetch('state');let s=await r.json();
let app=document.getElementById('app');app.innerHTML='';
for(const m of ['face','body','sound']){let x=(s.modalities||{})[m]||{};
let cls=x.status=='available'&&x.fresh?'a':'u';
app.innerHTML+=`<div class=card><div class=k>${m.toUpperCase()}</div>
<div class="v ${cls}">${x.status||'unavailable'}${x.stale?' (stale)':''}</div>
<div class=k>quality ${x.quality==null?'--':x.quality}</div></div>`;}
app.innerHTML+=`<div class=card><div class=k>FUSION</div>
<div class="v ${s.fusion_status=='available'?'a':'u'}">${s.fusion_status||'unavailable'}</div>
<div class=k>combined ${s.prediction==null?'--':s.prediction}</div></div>`;
document.getElementById('note').textContent=(s.note||'')+' | '+(s.provenance||'');}
setInterval(tick,500);tick();
</script></body></html>"""


def make_handler(provider):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/state"):
                self._send(json.dumps(provider()).encode(), "application/json")
            else:
                self._send(PAGE.encode(), "text/html; charset=utf-8")
    return H


class LoopbackPreview:
    def __init__(self, provider, host="127.0.0.1", port=8000):
        self.httpd = ThreadingHTTPServer((host, port), make_handler(provider))

    @property
    def url(self):
        a = self.httpd.server_address
        return f"http://{a[0]}:{a[1]}/"

    def start_background(self):
        t = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        t.start()
        return t

    def serve_forever(self):
        self.httpd.serve_forever()

    def stop(self):
        self.httpd.shutdown()


def static_provider():
    aligned = {m: {"record": None, "age_s": None, "stale": True} for m in MODALITIES}
    return combine(aligned)


class IntegratedProvider:
    """Camera owns face+abdomen frames; microphone owns audio. Each capture thread
    pushes a record to the shared synchronizer; the provider returns the combined
    record with trained fusion gated unavailable."""

    def __init__(self, device=0, task=None, checkpoint=None):
        self.sync = Synchronizer()
        self.device = device
        self.task = task
        self.fusion = FusionInference(checkpoint)
        self._stop = threading.Event()
        self._threads = []

    def _camera_loop(self):
        import cv2
        from body.live import BodyPipeline
        body = BodyPipeline(task_path=self.task)
        cam = cv2.VideoCapture(self.device)
        try:
            while not self._stop.is_set() and cam.isOpened():
                ok, frame = cam.read()
                if not ok:
                    break
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rec = body.step(frame, gray, time.monotonic())
                rec.pop("_box", None)
                self.sync.add("body", rec)
        finally:
            cam.release()

    def _mic_loop(self):
        import sounddevice as sd
        from sound.live import SoundPipeline
        from sound.features import FS, HOP_S
        snd = SoundPipeline()
        hop = int(FS * HOP_S)
        while not self._stop.is_set():
            chunk = sd.rec(hop, samplerate=FS, channels=1, dtype="float32")
            sd.wait()
            rec, _, _ = snd.push(chunk[:, 0])
            self.sync.add("sound", rec)

    def start(self):
        for target in (self._camera_loop, self._mic_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        self._stop.set()

    def __call__(self):
        cov = self.sync.coverage()
        fus = self.fusion.predict({}, {}, {}, cov)
        return combine(self.sync.aligned(), fusion_result=fus)


def self_test():
    import urllib.request
    p = LoopbackPreview(static_provider, port=0)
    p.start_background()
    state = json.loads(urllib.request.urlopen(p.url + "state", timeout=5).read())
    assert state["modality"] == "multimodal" and state["status"] == "unavailable"
    assert state["fusion_status"] == "unavailable"
    page = urllib.request.urlopen(p.url, timeout=5).read()
    assert b"SilentVoice" in page
    p.stop()
    print("PASS multimodal.server self-test:", p.url, "fusion", state["fusion_status"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--task")
    ap.add_argument("--checkpoint")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    if args.demo:
        provider = static_provider
    else:
        prov = IntegratedProvider(args.device, args.task, args.checkpoint)
        prov.start()
        provider = prov
    preview = LoopbackPreview(provider, port=args.port)
    print("SilentVoice integrated preview at", preview.url, "(Ctrl-C to stop)")
    try:
        preview.serve_forever()
    except KeyboardInterrupt:
        preview.stop()


if __name__ == "__main__":
    main()
