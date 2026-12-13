"""PinPoint: local web app (Python standard library server, no extra web packages).

Run from the project root:
  source env.sh && python app/server.py        # then open http://127.0.0.1:8765
  (Windows: activate your venv, then `python app\\server.py`)

Two pages
  Results  training and test results of every experiment, read from results/ (works without
           torch/ultralytics installed)
  Detect   upload your own image and run a trained model on it
             scan   binarized scan + golden template -> reference-aware model (deeppcb_final.pt)
             photo  colour photo of a board, tiled    -> colour model           (pku_final.pt)
           "Random test sample" loads an image from the local test sets (data/yolo/...), and its
           ground-truth boxes are drawn in green next to the predictions (red).

Device: CUDA if available, else Apple MPS, else CPU. Override with PINPOINT_DEVICE=cpu (or cuda:0, mps).
Only listens on 127.0.0.1; nothing leaves the machine.
"""
import base64
import csv
import importlib.util
import json
import os
import random
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
WEIGHTS = {
    "scan": [ROOT / "results/E-final/deeppcb_final.pt", ROOT / "runs/E-final/weights/last.pt"],
    "photo": [ROOT / "results/E-final/pku_final.pt", ROOT / "runs/E05/weights/best.pt"],
}
RESULTS = ROOT / "results"
DEEPPCB = ROOT / "data/yolo/deeppcb"
PKU_FULL = ROOT / "data/yolo/pku/full_test"
HOST, PORT = "127.0.0.1", 8765
MAX_BODY = 60 * 1024 * 1024  # uploads arrive as base64 data URLs
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}

# Experiments shown on the Results page (descriptions from findings.md), in the order they were run.
EXPERIMENTS = [
    ("E01_coco_zeroshot", "COCO weights, no training", "DeepPCB", "metrics_test_agnostic.json"),
    ("E03a_earlystop", "Trained on scans, early-stopped (patience 5)", "DeepPCB", "metrics_test.json"),
    ("E03", "Trained on grayscale scans (first model)", "DeepPCB", "metrics_test.json"),
    ("E08", "Scan + template input", "DeepPCB", "metrics_test.json"),
    ("E08b", "E08 + random template shifts (up to 2 px)", "DeepPCB", "metrics_test.json"),
    ("E-final", "E08b recipe on train + val (final scan model)", "DeepPCB", "metrics_test.json"),
    ("E04", "Scan model (E03) on colour photos, no colour training", "PKU", "metrics_test.json"),
    ("E05", "COCO -> colour photos (final colour model)", "PKU", "metrics_test.json"),
    ("E06", "Scan model -> colour photos", "PKU", "metrics_test.json"),
]
FINAL = {"scan": "E-final", "photo": "E05"}

_models, _device, _lock = {}, None, threading.Lock()


# ---------- model + inference ----------

def device():
    global _device
    if _device is None:
        import torch
        _device = os.environ.get("PINPOINT_DEVICE") or (
            "cuda:0" if torch.cuda.is_available()
            else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
            else "cpu")
    return _device


def weights_path(mode):
    return next((p for p in WEIGHTS[mode] if p.exists()), None)


def model(mode):
    with _lock:  # ThreadingHTTPServer: load each model once
        if mode not in _models:
            path = weights_path(mode)
            if path is None:
                raise FileNotFoundError(
                    f"no weights for '{mode}' mode. Put the file at "
                    f"{WEIGHTS[mode][0].relative_to(ROOT).as_posix()} (see results/E-final/MODEL_CARD.md, Reproduce)")
            from ultralytics import YOLO
            _models[mode] = YOLO(str(path))
        return _models[mode]


def decode(data_url, grayscale=False):
    import cv2
    import numpy as np
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not read the image (use PNG, JPEG or BMP)")
    return img


def encode(img, ext=".jpg"):
    import cv2
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 90] if ext == ".jpg" else [])
    return f"data:{IMAGE_TYPES[ext]};base64," + base64.b64encode(buf).decode()


def run(req):
    import cv2
    from pku_analysis import predict_board  # tiling + merge

    mode = req.get("mode")
    if mode not in WEIGHTS:
        raise ValueError("mode must be 'scan' or 'photo'")
    if not req.get("image"):
        raise ValueError("no image")
    conf = min(max(float(req.get("conf", 0.25)), 0.01), 0.99)
    net, dev = model(mode), device()
    t0 = time.perf_counter()
    if mode == "scan":
        if not req.get("template"):
            raise ValueError("scan mode needs a golden template image")
        test = decode(req["image"], grayscale=True)
        temp = decode(req["template"], grayscale=True)
        if temp.shape != test.shape:
            temp = cv2.resize(temp, (test.shape[1], test.shape[0]))
        x = cv2.merge([test, temp, cv2.absdiff(test, temp)])
        r = net.predict(x, conf=conf, device=dev, verbose=False)[0].boxes
        dets = [(int(c), float(s), b.tolist()) for c, s, b in zip(r.cls, r.conf, r.xyxy.cpu())]
        vis, k = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR), 1.0
    else:
        img = decode(req["image"])
        scale = min(max(float(req.get("scale", 0.5)), 0.05), 2.0)
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        dets = predict_board(net, small, conf, device=dev)
        vis, k = img, 1 / scale
    ms = (time.perf_counter() - t0) * 1000

    thick = max(2, round(max(vis.shape[:2]) / 400))
    for b in req.get("truth") or []:  # ground truth for samples, green
        cv2.rectangle(vis, (int(b[1]), int(b[2])), (int(b[3]), int(b[4])), (0, 200, 0), thick + 1)
    out = []
    for c, s, b in sorted(dets, key=lambda d: -d[1]):
        x1, y1, x2, y2 = (int(v * k) for v in b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 0, 255), thick)
        cv2.putText(vis, f"{len(out) + 1} {NAMES[c]} {s:.2f}", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.25 * thick, (0, 0, 255), max(1, thick // 2))
        out.append({"class": NAMES[c], "confidence": round(s, 3), "box": [x1, y1, x2, y2]})
    return {"annotated": encode(vis), "detections": out, "ms": round(ms, 1), "device": dev,
            "size": [int(vis.shape[1]), int(vis.shape[0])]}


def sample(kind):
    """A random test image from the local datasets, with its ground-truth boxes in pixels."""
    import cv2
    if kind == "scan":
        if not (DEEPPCB / "manifest.csv").exists():
            raise FileNotFoundError("DeepPCB test set not found in data/yolo/deeppcb (run src/prepare_deeppcb.py)")
        with open(DEEPPCB / "manifest.csv", newline="") as f:
            rows = [m for m in csv.DictReader(f) if m["split"] == "test"]
        m = random.choice(rows)
        truth = []
        for line in (DEEPPCB / m["label"]).read_text().split("\n"):
            if line.strip():
                c, cx, cy, w, h = map(float, line.split())
                truth.append([int(c), (cx - w / 2) * 640, (cy - h / 2) * 640, (cx + w / 2) * 640, (cy + h / 2) * 640])
        return {"mode": "scan", "name": m["id"], "truth": truth,
                "image": encode(cv2.imread(str(DEEPPCB / m["image"])), ".png"),
                "template": encode(cv2.imread(str(DEEPPCB / m["template"])), ".png")}
    boards = sorted(PKU_FULL.glob("*.jpg"))
    if not boards:
        raise FileNotFoundError("PKU test boards not found in data/yolo/pku/full_test (run src/prepare_pku.py)")
    jpg = random.choice(boards)
    truth = [[int(v[0]), *map(float, v[1:])] for v in
             (l.split() for l in jpg.with_suffix(".txt").read_text().splitlines() if l.strip())]
    # full_test boards are already downscaled x0.5, so send them as-is with scale 1.0
    return {"mode": "photo", "name": jpg.stem, "truth": truth, "scale": 1.0,
            "image": encode(cv2.imread(str(jpg)))}


def status():
    return {
        "ml_installed": all(importlib.util.find_spec(m) is not None for m in ("ultralytics", "cv2", "torch")),
        "models": {m: (p.relative_to(ROOT).as_posix() if (p := weights_path(m)) else None) for m in WEIGHTS},
        "expected_weights": {m: WEIGHTS[m][0].relative_to(ROOT).as_posix() for m in WEIGHTS},
    }


# ---------- results (read-only, standard library only) ----------

def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def results():
    exps = []
    for eid, desc, data, metrics_file in EXPERIMENTS:
        m = read_json(RESULTS / eid / metrics_file)
        if not m:
            continue
        t = read_json(RESULTS / eid / "train_summary.json") or {}
        exps.append({"id": eid, "description": desc, "dataset": data,
                     "mAP50": m.get("mAP50"), "mAP50-95": m.get("mAP50-95"),
                     "precision": m.get("precision"), "recall": m.get("recall"),
                     "class_agnostic": m.get("class_agnostic", False),
                     "train_minutes": t.get("train_minutes"), "epochs": t.get("epochs_run")})
    models = {}
    for mode, eid in FINAL.items():
        d = RESULTS / eid
        models[mode] = {"id": eid, "metrics": read_json(d / "metrics_test.json"),
                        "train": read_json(d / "train_summary.json")}
    return {"models": models, "experiments": exps}


# ---------- HTTP ----------

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json", cache=False):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "max-age=300" if cache else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        try:
            if url.path in ("/", "/index.html"):
                return self._send(200, (ROOT / "app/index.html").read_bytes(), "text/html; charset=utf-8")
            if url.path == "/api/results":
                return self._send(200, results())
            if url.path == "/api/status":
                return self._send(200, status())
            if url.path == "/api/sample":
                kind = "photo" if parse_qs(url.query).get("kind") == ["photo"] else "scan"
                return self._send(200, sample(kind))
        except Exception as e:  # e.g. datasets not prepared
            return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if urlsplit(self.path).path != "/api/predict":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                return self._send(413, {"error": f"request must be between 1 byte and {MAX_BODY // 2**20} MB"})
            self._send(200, run(json.loads(self.rfile.read(n))))
        except ModuleNotFoundError as e:
            self._send(500, {"error": f"{e}. Install the project requirements (requirements.txt) to run detection."})
        except FileNotFoundError as e:
            self._send(503, {"error": str(e)})
        except Exception as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):
        print(f"{self.command} {self.path.split('?')[0]} -> {args[1] if len(args) > 1 else ''}")


if __name__ == "__main__":
    print(f"PinPoint on http://{HOST}:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
