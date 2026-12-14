#!/usr/bin/env python3
"""Live training demo: a tiny local web page that runs scripts/finetune_osnet.py
for a short run and shows loss and validation results as they arrive.

Usage (from the repository root, with the project's virtualenv active):

    python demo/live_train.py --zip "/path/to/MARS/bbox_train.zip"

then open http://127.0.0.1:8765 in a browser and press "Start training".
Standard library only. Output goes to a temporary folder, never to models/.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "finetune_osnet.py"
PAGE = Path(__file__).resolve().parent / "live_train.html"
FULL_LOG = ROOT / "models" / "osnet_ft" / "train_log.csv"

EPOCH_RE = re.compile(r"epoch (\d+)/(\d+) loss ([\d.]+) \(ce ([\d.]+), tri ([\d.]+)\) "
                      r"val rank-1 ([\d.]+) mAP ([\d.]+)\s+(\d+)s")
COUNT_RE = re.compile(r"(\d+) images; train ids (\d+) \((\d+) imgs\), val ids (\d+) \((\d+) imgs\)")

state = {"status": "idle", "log": [], "batches": [], "epochs": [], "info": {},
         "started": None, "finished": None, "cmd": "", "best": None}
lock = threading.Lock()
proc = None


def full_run():
    rows = []
    try:
        for line in FULL_LOG.read_text().splitlines()[1:]:
            c = line.split(",")
            rows.append({"epoch": int(c[0]), "rank1": float(c[4]), "mAP": float(c[5])})
    except OSError:
        pass
    return rows


def reader(p):
    for raw in p.stdout:
        line = raw.rstrip("\n")
        with lock:
            if line.startswith("PROGRESS "):
                _, ep, i, n, loss, ce, tri = line.split()
                state["batches"].append({"epoch": int(ep), "i": int(i), "n": int(n),
                                         "loss": float(loss), "ce": float(ce), "tri": float(tri)})
                continue
            if "Warning" in line or line.lstrip().startswith(("warnings.warn", "dist =", "return torch")):
                continue
            state["log"].append(line)
            m = EPOCH_RE.search(line)
            if m:
                e, n, loss, ce, tri, r1, mp, secs = m.groups()
                state["epochs"].append({"epoch": int(e), "of": int(n), "loss": float(loss), "ce": float(ce),
                                        "tri": float(tri), "rank1": float(r1), "mAP": float(mp),
                                        "secs": int(secs)})
            m = COUNT_RE.search(line)
            if m:
                state["info"] = {"images": int(m[1]), "train_ids": int(m[2]), "train_imgs": int(m[3]),
                                 "val_ids": int(m[4]), "val_imgs": int(m[5])}
            if line.startswith("best val mAP"):
                state["best"] = line
    p.wait()
    with lock:
        state["status"] = "done" if p.returncode == 0 else "error"
        state["finished"] = time.time()
        if p.returncode != 0:
            state["log"].append(f"process exited with code {p.returncode}")


def start(args, cfg):
    global proc
    with lock:
        if state["status"] == "running":
            return
        out = tempfile.mkdtemp(prefix="live_demo_")
        cmd = [sys.executable, "-W", "ignore", str(SCRIPT), "--zip", args.zip, "--out", out,
               "--device", args.device, "--epochs", str(cfg["epochs"]), "--iters", str(cfg["iters"]),
               "--max-ids", str(cfg["max_ids"]), "--progress"]
        state.update(status="running", log=[], batches=[], epochs=[], info={}, best=None,
                     started=time.time(), finished=None, cmd=" ".join(cmd[2:]).replace(args.zip, "<MARS zip>"))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            cwd=str(ROOT))
    threading.Thread(target=reader, args=(proc,), daemon=True).start()


def make_handler(args):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/state":
                with lock:
                    s = dict(state)
                    s["elapsed"] = (s["finished"] or time.time()) - s["started"] if s["started"] else 0
                    s["full"] = full_run()
                    s["log"] = s["log"][-40:]
                self.send(200, json.dumps(s))
            else:
                self.send(404, "not found", "text/plain")

        def do_POST(self):
            if self.path == "/start":
                n = int(self.headers.get("Content-Length", 0))
                try:
                    cfg = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    cfg = {}
                cfg = {"epochs": max(1, min(int(cfg.get("epochs", 1)), 3)),
                       "iters": max(5, min(int(cfg.get("iters", 40)), 150)),
                       "max_ids": max(50, min(int(cfg.get("max_ids", 150)), 625))}
                start(args, cfg)
                self.send(200, json.dumps({"ok": True}))
            else:
                self.send(404, "not found", "text/plain")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="path to MARS bbox_train.zip")
    ap.add_argument("--device", default="mps", help="mps | cuda | cpu")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not Path(args.zip).exists():
        sys.exit(f"MARS zip not found: {args.zip}")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args))
    print(f"Live demo ready: open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        if proc and proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    main()
