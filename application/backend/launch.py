"""Backend-app launcher with honest preflight checks (preflight + start).

  python -P -B -m application.backend.launch                # preflight + start app
  python -P -B -m application.backend.launch --mode replay  # open spinal replay
  python -P -B -m application.backend.launch --preflight    # checks only, no serve
  python -P -B -m application.backend.launch --self-test    # preflight assertions

Complements the frontend's own single-command launcher
(application/frontend/run_neurotwin.py, by Sarvesh): this one preflights and starts
THIS backend app (application.backend.run). Runs a readiness check (Python,
numpy/torch, port, checkpoints, voice config) and prints an honest status table --
unavailable components are shown as unavailable, never hidden behind a fabricated
success -- then starts the loopback app, which serves BOTH modes:
  /live    live camera + microphone (face/body/sound)
  /replay  NeuroTwin spinal replay (synthetic rehearsal or authorized recorded)

Child server is stopped cleanly on Ctrl-C. Weights/datasets/.env stay local.
"""
import argparse
import importlib
import os
import socket


def _check_import(name):
    try:
        m = importlib.import_module(name)
        return True, getattr(m, "__version__", "ok")
    except Exception as e:
        return False, f"{type(e).__name__}"


def _port_free(host, port):
    if port == 0:
        return True
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def preflight(host="127.0.0.1", port=8000):
    checks = []
    import sys
    checks.append(("python", True, sys.version.split()[0]))
    for mod in ("numpy", "torch"):
        ok, info = _check_import(mod)
        checks.append((mod, ok, info))
    checks.append(("port %d free" % port, _port_free(host, port), host))
    # checkpoints (local, gitignored) -- optional; app degrades honestly without them
    spinal_ck = os.path.exists(os.path.join("runs", "spinal_nstfnet_synth.pt"))
    checks.append(("spinal synthetic checkpoint", spinal_ck,
                   "runs/spinal_nstfnet_synth.pt" if spinal_ck else "absent -> NSTF-Net unavailable"))
    face_ck = os.path.exists(os.path.join("checkpoints", "resnet18.pth"))
    checks.append(("face encoder checkpoint", face_ck,
                   "checkpoints/resnet18.pth" if face_ck else "absent -> face stream unavailable"))
    # voice config (no key -> local fallback, not a failure)
    from application.backend.voice import VoiceConfig
    vc = VoiceConfig.from_env()
    checks.append(("ElevenLabs voice", True,
                   "ready" if vc.can_synthesize() else "local fallback (no key/disabled)"))
    return checks


def _print_checks(checks):
    print("SilentVoice / NeuroTwin preflight")
    for name, ok, info in checks:
        mark = "OK " if ok else "-- "
        print(f"  [{mark}] {name:<28} {info}")
    hard = [c for c in checks if c[0] in ("numpy", "torch", "python") and not c[1]]
    return not hard


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--mode", choices=("menu", "live", "replay"), default="menu",
                    help="informational landing hint; the server serves both modes")
    ap.add_argument("--enable-tts", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="run checks and exit")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        checks = preflight(args.host, 0)
        assert _print_checks(checks)                       # numpy/torch/python present
        names = {c[0] for c in checks}
        assert "ElevenLabs voice" in names and any("checkpoint" in n for n in names)
        print("PASS application.backend.launch preflight self-test")
        return

    checks = preflight(args.host, args.port)
    ready = _print_checks(checks)
    if args.preflight:
        return
    if not ready:
        print("Blocked: a required dependency (numpy/torch/python) is missing. "
              "Install it and retry; not starting the server.")
        return
    if not _port_free(args.host, args.port):
        print(f"Blocked: port {args.port} is in use. Choose another with --port.")
        return
    landing = {"menu": "/", "live": "/live", "replay": "/replay"}[args.mode]
    print(f"Starting app -> http://{args.host}:{args.port}{landing}")
    from application.backend.run import AppState, App
    state = AppState(enable_tts=args.enable_tts)
    app = App(state, host=args.host, port=args.port)
    print("  NSTF-Net:", state.replay.model_state(), "(Ctrl-C to stop)")
    try:
        app.serve_forever()
    except KeyboardInterrupt:
        app.stop()
        print("stopped.")


if __name__ == "__main__":
    main()
