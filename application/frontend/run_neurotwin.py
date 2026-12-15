"""Start and check the local NeuroTwin frontend and synthetic NSTF service."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser

FRONTEND = Path(__file__).resolve().parent
ROOT = FRONTEND.parents[1]
CHECKPOINT = ROOT / "local_data" / "nstf-synthetic.pt"
LOOPBACK_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def frontend_request(url, scenario=None):
    request = urllib.request.Request(url)
    if scenario is not None:
        request = urllib.request.Request(
            url,
            data=json.dumps({"scenario": scenario}).encode(),
            headers={"Content-Type": "application/json"},
        )
    with LOOPBACK_HTTP.open(request, timeout=4) as response:
        return response.read()


def wait_for_frontend(url, processes):
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        for name, process in processes:
            if process.poll() is not None and name != "Multimodal backend":
                raise RuntimeError(f"{name} exited during startup (code {process.returncode}).")
        try:
            frontend_request(url)
            return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError("NeuroTwin did not respond within 20 seconds.")


def verify_replay(url):
    deadline = time.monotonic() + 15
    while True:
        baseline = json.loads(frontend_request(url + "api/spinal/replay", "baseline"))
        if baseline.get("reason") != "service_unavailable" or time.monotonic() >= deadline:
            break
        time.sleep(0.25)

    for scenario, expected in (("baseline", False), ("stimulus", True)):
        state = baseline if scenario == "baseline" else json.loads(
            frontend_request(url + "api/spinal/replay", scenario)
        )
        if state.get("status") != "available" or state.get("event_detected") is not expected:
            raise RuntimeError(
                f"NSTF {scenario} check failed ({state.get('reason') or state.get('status')})."
            )
        print(f"NSTF {scenario}: score {state['score']:.3f} · event {expected}", flush=True)


def port_in_use(port):
    with socket.socket() as probe:
        probe.settimeout(0.4)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def verify_live_backend(url):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        try:
            state = json.loads(frontend_request(url + "api/state"))
            if state.get("modality") == "multimodal":
                print("Local multimodal backend connected.", flush=True)
                return
        except (OSError, ValueError):
            time.sleep(0.3)
    print("Local multimodal backend did not return usable state. You can still run spinal replay.", flush=True)


def run(args):
    port_names = [("Frontend", args.frontend_port), ("NSTF", args.spinal_port)]
    if len({args.frontend_port, args.spinal_port, args.backend_port}) != 3:
        raise RuntimeError("Frontend, NSTF, and live backend ports must be distinct.")
    for name, port in port_names:
        if port_in_use(port):
            raise RuntimeError(
                f"{name} port {port} is already in use. Stop the previous server or choose another port."
            )

    live_mode = args.live_backend
    if live_mode != "external" and port_in_use(args.backend_port):
        if live_mode == "devices":
            raise RuntimeError(f"Live backend port {args.backend_port} is already in use.")
        live_mode = "external"
        print("Using the existing local backend on the configured port.", flush=True)

    if subprocess.run([sys.executable, "-c", "import torch"], cwd=ROOT).returncode:
        raise RuntimeError("Install PyTorch into this Python environment before launching NSTF.")
    if not CHECKPOINT.is_file():
        print("Training the initial synthetic NSTF checkpoint…", flush=True)
        subprocess.run([sys.executable, str(FRONTEND / "train_nstf.py")], cwd=ROOT, check=True)

    processes = []
    launch = [
        ("NSTF", ["nstf_service.py", "--port", str(args.spinal_port)]),
        ("Frontend", ["serve.py", "--port", str(args.frontend_port),
                      "--spinal-port", str(args.spinal_port), "--backend-port", str(args.backend_port),
                      "--live-source", live_mode]),
    ]
    if live_mode != "external":
        backend = ["-u", "-m", "multimodal.server", "--port", str(args.backend_port)]
        if live_mode == "preview":
            backend.append("--demo")
        else:
            backend.extend(("--device", str(args.camera)))
            if args.pose_task:
                backend.extend(("--task", args.pose_task))
        launch.append(("Multimodal backend", backend))
    try:
        for name, command in launch:
            if command[0].endswith(".py"):
                command = [str(FRONTEND / command[0]), *command[1:]]
            process = subprocess.Popen([sys.executable, *command], cwd=ROOT)
            processes.append((name, process))
        url = f"http://127.0.0.1:{args.frontend_port}/"
        wait_for_frontend(url, processes)
        verify_replay(url)
        if live_mode != "external":
            verify_live_backend(url)
        print(f"NeuroTwin ready at {url} · Ctrl+C stops the services started here.", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        while True:
            for name, process in processes:
                if process.poll() is not None:
                    if name == "Multimodal backend":
                        print(f"Multimodal backend exited (code {process.returncode}). Spinal replay is still running.",
                              flush=True)
                        break
                    raise RuntimeError(f"{name} exited (code {process.returncode}).")
            else:
                time.sleep(0.5)
                continue
            processes.remove((name, process))
    finally:
        for _, process in processes:
            if process.poll() is None:
                process.terminate()
        for _, process in processes:
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend-port", type=int, default=5173)
    parser.add_argument("--spinal-port", type=int, default=8001)
    parser.add_argument("--backend-port", type=int, default=8000)
    parser.add_argument(
        "--live-backend", choices=("preview", "devices", "external"), default="preview",
        help="Start the backend with no devices, use real device inputs, or use an existing process",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index for device mode")
    parser.add_argument("--pose-task", help="Path to the backend's MediaPipe pose task in device mode")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not all(1 <= p <= 65535 for p in (args.frontend_port, args.spinal_port, args.backend_port)):
        parser.error("Ports must be between 1 and 65535.")
    try:
        run(args)
    except KeyboardInterrupt:
        return 0
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"NeuroTwin startup: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
