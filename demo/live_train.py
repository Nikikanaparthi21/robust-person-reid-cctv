#!/usr/bin/env python3
"""Live demo: a tiny local web page that (1) fine-tunes OSNet on MARS for a short
run, (2) embeds a MARS test subset with the freshly trained weights, and (3) builds
the data for the review viewer and opens it (demo/index_live.html).

Usage (from the repository root, with the project's virtualenv active):

    python demo/live_train.py --zip "/path/to/MARS/bbox_train.zip"

then open http://127.0.0.1:8765 in a browser and press "Start".
Standard library only. Weights go to a temporary folder, never to models/.
Viewer data goes to demo/data_live/ (git-ignored; MARS images are never committed).
--test-zip defaults to bbox_test.zip next to the training zip.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "finetune_osnet.py"
DEMO = Path(__file__).resolve().parent
PAGE = DEMO / "live_train.html"
LIVE_DIR = DEMO / "data_live"
FULL_LOG = ROOT / "models" / "osnet_ft" / "train_log.csv"

EPOCH_RE = re.compile(r"epoch (\d+)/(\d+) loss ([\d.]+) \(ce ([\d.]+), tri ([\d.]+)\) "
                      r"val rank-1 ([\d.]+) mAP ([\d.]+)\s+(\d+)s")
COUNT_RE = re.compile(r"(\d+) images; train ids (\d+) \((\d+) imgs\), val ids (\d+) \((\d+) imgs\)")

STAGES = ["train", "embed", "build"]
state = {"status": "idle", "stage": "", "viewer": False, "log": [], "batches": [], "epochs": [], "info": {},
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


def parse_line(line):
    """Training output only: progress, epoch result, data counts."""
    if line.startswith("PROGRESS "):
        _, ep, i, n, loss, ce, tri = line.split()
        state["batches"].append({"epoch": int(ep), "i": int(i), "n": int(n),
                                 "loss": float(loss), "ce": float(ce), "tri": float(tri)})
        return True
    m = EPOCH_RE.search(line)
    if m:
        e, n, loss, ce, tri, r1, mp, secs = m.groups()
        state["epochs"].append({"epoch": int(e), "of": int(n), "loss": float(loss), "ce": float(ce),
                                "tri": float(tri), "rank1": float(r1), "mAP": float(mp), "secs": int(secs)})
    m = COUNT_RE.search(line)
    if m:
        state["info"] = {"images": int(m[1]), "train_ids": int(m[2]), "train_imgs": int(m[3]),
                         "val_ids": int(m[4]), "val_imgs": int(m[5])}
    return False


def run_stage(name, cmd):
    """Run one subprocess, stream its output into the log. Returns True on success."""
    global proc
    with lock:
        state["stage"] = name
        state["log"].append(f"--- {name} ---")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            cwd=str(ROOT))
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        with lock:
            if name == "train" and parse_line(line):
                continue
            if "Warning" in line or line.lstrip().startswith(("warnings.warn", "dist =", "return torch")):
                continue
            if line.strip():
                state["log"].append(line[-300:])
    proc.wait()
    with lock:
        if proc.returncode != 0:
            state["log"].append(f"{name} exited with code {proc.returncode}")
    return proc.returncode == 0


def pipeline(args, cfg):
    py = [sys.executable, "-W", "ignore"]
    tmp = Path(tempfile.mkdtemp(prefix="live_demo_"))
    ok = run_stage("train", py + [str(SCRIPT), "--zip", args.zip, "--out", str(tmp / "ft"),
                                  "--device", args.device, "--epochs", str(cfg["epochs"]),
                                  "--iters", str(cfg["iters"]), "--max-ids", str(cfg["max_ids"]), "--progress"])
    if ok and cfg["viewer"]:
        emb = tmp / "emb" / "mars_test_live"
        emb.parent.mkdir(parents=True, exist_ok=True)
        ok = run_stage("embed", py + [str(ROOT / "scripts" / "extract_embeddings.py"), "--zip", args.test_zip,
                                      "--out", str(emb), "--model", "osnet_x1_0",
                                      "--weights", str(tmp / "ft" / "best.pth"), "--device", args.device,
                                      "--max-ids", str(cfg["test_ids"]),
                                      "--max-distractor-tracklets", str(cfg["distractors"])])
    if ok and cfg["viewer"]:
        shutil.rmtree(LIVE_DIR, ignore_errors=True)
        note = (f"OSNet x1_0 fine-tuned LIVE in this session ({cfg['epochs']} epoch, {cfg['iters']} batches, "
                f"{cfg['max_ids']} identities) on MARS train; frame embeddings, mean-pooled per tracklet")
        ok = run_stage("build", py + [str(ROOT / "scripts" / "build_demo.py"),
                                      "--features", str(emb) + ".npy", "--names", str(emb) + "_names.txt",
                                      "--zip", args.test_zip, "--out", str(LIVE_DIR), "--model-note", note])
    with lock:
        state["status"] = "done" if ok else "error"
        state["viewer"] = bool(ok and cfg["viewer"] and (LIVE_DIR / "data.js").exists())
        state["stage"] = "done" if ok else state["stage"]
        state["finished"] = time.time()


def start(args, cfg):
    with lock:
        if state["status"] == "running":
            return
        state.update(status="running", stage="train", viewer=False, log=[], batches=[], epochs=[], info={},
                     best=None, started=time.time(), finished=None, cmd="", cfg=cfg)
    threading.Thread(target=pipeline, args=(args, cfg), daemon=True).start()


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
            elif self.path.split("?")[0] == "/index_live.html":
                src = DEMO / "index_mars.html"
                if not src.exists():
                    src = DEMO / "index.html"
                txt = src.read_text().replace("data_mars/", "data_live/")
                txt = txt.replace('"data/"', '"data_live/"').replace('"data/data.js"', '"data_live/data.js"')
                self.send(200, txt.encode(), "text/html; charset=utf-8")
            elif self.path.split("?")[0].startswith("/data_live/"):
                rel = self.path.split("?")[0].lstrip("/")
                f = (DEMO / rel).resolve()
                if DEMO.resolve() not in f.parents or not f.is_file():
                    return self.send(404, "not found", "text/plain")
                ctype = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".jpg": "image/jpeg",
                         ".png": "image/png"}.get(f.suffix, "application/octet-stream")
                self.send(200, f.read_bytes(), ctype)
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
                       "max_ids": max(50, min(int(cfg.get("max_ids", 150)), 625)),
                       "viewer": bool(cfg.get("viewer", True)),
                       "test_ids": max(10, min(int(cfg.get("test_ids", 30)), 100)),
                       "distractors": max(0, min(int(cfg.get("distractors", 60)), 150))}
                start(args, cfg)
                self.send(200, json.dumps({"ok": True}))
            else:
                self.send(404, "not found", "text/plain")
    return H


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", required=True, help="path to MARS bbox_train.zip")
    ap.add_argument("--device", default="mps", help="mps | cuda | cpu")
    ap.add_argument("--test-zip", help="MARS bbox_test.zip (default: next to the training zip)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    if not Path(args.zip).exists():
        sys.exit(f"MARS zip not found: {args.zip}")
    args.test_zip = args.test_zip or str(Path(args.zip).parent / "bbox_test.zip")
    if not Path(args.test_zip).exists():
        print(f"note: {args.test_zip} not found; the review-viewer step will be skipped on error")
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args))
    print(f"Live demo ready: open http://127.0.0.1:{args.port}  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        if proc is not None and proc.poll() is None:
            proc.terminate()


if __name__ == "__main__":
    main()
